"""HITS: hindsight interception-time scoring (doc/HITS_后见截获时间自模仿_构思方案.md).

R-online queries T forward on the constant-twist table future (tau*_priv, the
shaping potential). HITS queries the same T backward on the object trajectory
that was actually recorded, once an episode succeeds:

  tau*_hind(s_t) = min(first h with min_c T(s_t, g_c^real(t + h)) <= h,
                       time(t_c) - time(t))

t_c is the recorded interception (the EE first within the contact tolerance of
a grasp candidate). Futures are used only up to the censor time t_x: the first
of t_c, object slip on the table, and a chassis-table collision, so that the
recorded object motion is still independent of the robot's actions.

Part 1 (HITS-lite) efficiency, from the engagement step t_e (first tau*_hind <=
engageThreshold):

  eta = min((tau*_hind(s_e) + c_hat) / (time(t_succ) - time(t_e)), 1)

Part 2 (full HITS) replaces the ratio by the additive hindsight regret. With
the achievable interception time A_t = time(t) + tau*_hind(s_t):

  rho_t  = A_{min(t + k, t_c)} - A_t                       (time lost over k steps)
  p_t    = clip(1 - rho_t / elapsed, 0, 1)                 (per-transition progress)
  R      = (time(t_succ) - time(t_e)) - (tau*_hind(s_e) + c_hat)

eta = 1 - R / D divides by the realized duration D, which itself depends on
the car's luck; R does not. c_hat is a low quantile of the post-interception
duration over recent successes. Training-only: the actor's observations are
unchanged. Pure torch, no Isaac Gym.
"""

import torch

from modules.reachability import (grasp_positions_world, intercept_time, planar_carrier_future,
                                  quat_to_matrix, to_query_frame)
from utils.config import HITS_MODES
# Margins of horizons beyond the censor time: never reached, so tau* uses the
# earlier horizons or the realized interception time.
_UNAVAILABLE_MARGIN = -1.0e3
_PAD_TIME = 1.0e6
# Minimum standard deviation (seconds) of the regret in the centered bonus.
_CENTERED_MIN_STD = 0.05


# ------------------------------------------------------------------ track rows
def track_widths(state_dim):
    """Field widths of one packed track row (HITSEvaluator.pack, unpack_track)."""
    return (("state", int(state_dim)), ("origin", 3), ("yaw", 1), ("time", 1), ("obj_pos", 3),
            ("obj_quat", 4), ("table_pos", 3), ("table_yaw", 1), ("twist", 3), ("lifted", 1))


def track_width(state_dim):
    return sum(width for _, width in track_widths(state_dim))


def unpack_track(track, state_dim):
    """Views of a packed track [..., D]; width-1 fields lose their last dimension."""
    fields, start = {}, 0
    for name, width in track_widths(state_dim):
        view = track[..., start:start + width]
        fields[name] = view[..., 0] if width == 1 else view
        start += width
    if start != track.shape[-1]:
        raise ValueError("packed HITS track has an unexpected width")
    fields["lifted"] = fields["lifted"] > 0.5
    return fields


# ------------------------------------------------------------- interpolation
def nlerp_quaternions(q0, q1, fraction):
    """Normalized linear interpolation of xyzw quaternions [..., 4] (shortest arc)."""
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    q = q0 + fraction[..., None] * (q1 - q0)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)


def sample_track(times, positions, quaternions, query):
    """Recorded poses at query times, interpolated between samples.

    times [M, L] nondecreasing (pad unused entries with large increasing values),
    positions [M, L, 3], quaternions [M, L, 4], query [M, H] seconds. Queries
    outside the recorded range are clamped to its ends.
    """
    length = times.shape[1]
    index = torch.searchsorted(times.contiguous(), query.contiguous(), right=True) - 1
    index = index.clamp(0, max(length - 2, 0))
    upper = (index + 1).clamp(max=length - 1)
    t0, t1 = times.gather(1, index), times.gather(1, upper)
    fraction = ((query - t0) / (t1 - t0).clamp_min(1e-6)).clamp(0., 1.)

    def take(values, idx):
        return values.gather(1, idx[..., None].expand(-1, -1, values.shape[-1]))

    p0, p1 = take(positions, index), take(positions, upper)
    position = p0 + fraction[..., None] * (p1 - p0)
    quaternion = nlerp_quaternions(take(quaternions, index), take(quaternions, upper), fraction)
    return position, quaternion


def padded_times(times, lengths):
    """times [M, L] with rows at or beyond lengths [M] replaced by large increasing values."""
    steps = torch.arange(times.shape[1], device=times.device)
    pad = steps[None, :] >= lengths[:, None]
    return torch.where(pad, _PAD_TIME + steps[None, :].to(times.dtype), times)


# ------------------------------------------------------------ T on recorded rows
@torch.no_grad()
def hindsight_intercept_times(model, states, origins, yaws, row_times, track_times, track_pos,
                              track_quat, grasp_in_object, censor_times, contact_times, horizons,
                              max_time):
    """tau*_hind [M] for M rows, each a recorded step of one episode.

    states [M, S], origins [M, 3], yaws [M] and row_times [M] describe the row's
    step; track_times [M, L], track_pos [M, L, 3], track_quat [M, L, 4] are its
    episode's recorded object track; grasp_in_object [M, C, 4, 4]; censor_times
    and contact_times [M] in episode seconds (contact_times = inf: no cap);
    horizons [H] start at 0.
    """
    query = row_times[:, None] + horizons[None, :]
    available = query <= censor_times[:, None] + 1e-6
    available[:, 0] = True
    pos, quat = sample_track(track_times, track_pos, track_quat, query)
    goals = to_query_frame(grasp_positions_world(pos, quat, grasp_in_object), origins, yaws)
    m, h, c, _ = goals.shape
    times = model(states, goals.reshape(m, h * c, 3)).reshape(m, h, c)
    margins = horizons[None, :] - times.min(dim=-1).values
    margins = torch.where(available, margins, torch.full_like(margins, _UNAVAILABLE_MARGIN))
    tau = intercept_time(margins, horizons, max_time)
    return torch.minimum(tau, (contact_times - row_times).clamp_min(0.))


@torch.no_grad()
def privileged_intercept_times(model, states, origins, yaws, obj_pos, obj_quat, table_pos, table_yaw,
                               twist, grasp_in_object, horizons, max_time):
    """tau*_priv [M] of recorded rows, as _update_margins computes it at that step.

    The constant-twist table future (planar_carrier_future) from the row's object
    and table poses and twist [M, 3] = (body vx, body vy, yaw rate).
    """
    pos, quat = planar_carrier_future(obj_pos, obj_quat, table_pos, table_yaw, twist[:, :2],
                                      twist[:, 2], horizons)
    goals = to_query_frame(grasp_positions_world(pos, quat, grasp_in_object), origins, yaws)
    m, h, c, _ = goals.shape
    times = model(states, goals.reshape(m, h * c, 3)).reshape(m, h, c)
    best = (horizons.view(1, -1, 1) - times).max(dim=-1).values
    return intercept_time(best, horizons, max_time)


# ------------------------------------------------------------------- scoring
def hindsight_scores(tau, times, engage, contact, succ, c_hat, window):
    """Hindsight regret and per-transition progress of B episodes.

    tau [B, L] tau*_hind (finite for rows <= contact), times [B, L] (padded),
    engage / contact / succ [B] row indices (engage <= contact <= succ), c_hat a
    scalar, window = k steps. Row j is also transition j (taken from state j).
    Returns progress [B, L] (1 outside transitions e..succ-1), rho [B, L]
    (time lost, 0 outside e..c-1), and pre / post / regret / duration [B].
    """
    b_count, length = tau.shape
    rows = torch.arange(b_count, device=tau.device)
    steps = torch.arange(length, device=tau.device)
    achievable = torch.where(torch.isfinite(tau), times + tau, torch.zeros_like(tau))
    following = torch.minimum(steps[None, :] + int(window), contact[:, None]).clamp(max=length - 1)
    rho = achievable.gather(1, following) - achievable
    elapsed = times.gather(1, following) - times
    pre_rows = (steps[None, :] >= engage[:, None]) & (steps[None, :] < contact[:, None])
    post_rows = (steps[None, :] >= contact[:, None]) & (steps[None, :] < succ[:, None])
    pre_progress = (1. - rho / elapsed.clamp_min(1e-3)).clamp(0., 1.)
    t_c, t_s, t_e = times[rows, contact], times[rows, succ], times[rows, engage]
    post_duration = (t_s - t_c).clamp_min(0.)
    c_hat = torch.as_tensor(c_hat, dtype=tau.dtype, device=tau.device)
    post_progress = (c_hat / post_duration.clamp_min(1e-3)).clamp(0., 1.)
    progress = torch.where(pre_rows, pre_progress,
                           torch.where(post_rows, post_progress[:, None].expand(-1, length),
                                       torch.ones_like(pre_progress)))
    pre = t_c - t_e - tau[rows, engage]
    post = post_duration - c_hat
    return {"progress": progress, "rho": torch.where(pre_rows, rho, torch.zeros_like(rho)),
            "pre": pre, "post": post, "regret": pre + post, "duration": t_s - t_e,
            "pre_rows": pre_rows}


def exogenous_luck(times, obj_pos, obj_quat, table_pos, table_yaw, twist, origin, row, censor_time,
                   horizon):
    """L_exo [B] and validity [B]: how much closer than the constant-twist forecast the
    object really was `horizon` seconds after `row` [B], along base -> object. Uses only
    the recorded track (no T). Valid when the track is uncensored up to that time."""
    rows = torch.arange(times.shape[0], device=times.device)
    start = times[rows, row]
    h = torch.tensor([float(horizon)], device=times.device, dtype=times.dtype)
    predicted, _ = planar_carrier_future(obj_pos[rows, row], obj_quat[rows, row], table_pos[rows, row],
                                         table_yaw[rows, row], twist[rows, row, :2], twist[rows, row, 2], h)
    actual, _ = sample_track(times, obj_pos, obj_quat, (start + horizon)[:, None])
    direction = (obj_pos[rows, row] - origin[rows, row])[:, :2]
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
    luck = ((predicted - actual)[:, 0, :2] * direction).sum(-1)
    return luck, start + horizon <= censor_time + 1e-6


def cell_features(times, obj_pos, obj_quat, origin, yaw, censor_time, horizon):
    """Archive key features [B, 4] from the recorded track (privileged, training only):
    d0 (base-object distance at reset), beta0 (object bearing in the base heading frame),
    u_r / u_t (radial / |tangential| mean object velocity over the first `horizon` s,
    or until the censor time; u_r < 0 is an approaching table)."""
    offset = (obj_pos[:, 0] - origin[:, 0])[:, :2]
    distance = torch.linalg.vector_norm(offset, dim=-1)
    cos, sin = torch.cos(yaw[:, 0]), torch.sin(yaw[:, 0])
    bearing = torch.atan2(-sin * offset[:, 0] + cos * offset[:, 1], cos * offset[:, 0] + sin * offset[:, 1])
    span = torch.minimum(torch.full_like(censor_time, float(horizon)), censor_time - times[:, 0]).clamp_min(1e-3)
    later, _ = sample_track(times, obj_pos, obj_quat, (times[:, 0] + span)[:, None])
    velocity = (later[:, 0, :2] - obj_pos[:, 0, :2]) / span[:, None]
    unit = offset / distance.clamp_min(1e-6)[:, None]
    radial = (velocity * unit).sum(-1)
    tangential = (velocity[:, 0] * unit[:, 1] - velocity[:, 1] * unit[:, 0]).abs()
    return torch.stack((distance, bearing, radial, tangential), dim=-1)


def spearman(x, y):
    """Rank correlation of two 1-D tensors (ties broken by order); NaN below 8 samples."""
    if x.numel() < 8:
        return x.new_tensor(float("nan"))
    rx = x.argsort().argsort().to(torch.float32)
    ry = y.argsort().argsort().to(torch.float32)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx * ry).sum() / (rx.square().sum().sqrt() * ry.square().sum().sqrt()).clamp_min(1e-8)


def _first_true(mask, default):
    """Index of the first True along dim 1, or `default` [B] where none is True."""
    steps = torch.arange(mask.shape[1], device=mask.device)
    first = torch.where(mask, steps[None, :], torch.full_like(mask, mask.shape[1], dtype=torch.long)).min(dim=1).values
    return torch.where(mask.any(dim=1), first, default)


class _Window:
    """Ring of the most recent scalar samples."""

    def __init__(self, size, device):
        self.values = torch.zeros(int(size), device=device)
        self.filled = 0
        self.head = 0

    def add(self, samples):
        size = self.values.numel()
        samples = samples[-size:]
        count = samples.numel()
        if count:
            index = (self.head + torch.arange(count, device=self.values.device)) % size
            self.values[index] = samples
            self.head = (self.head + count) % size
            self.filled = min(self.filled + count, size)
        return self.values[:self.filled]


class HITSEvaluator:
    """Per-environment episode recorder, hindsight scores at success, replay packets."""

    def __init__(self, num_envs, max_episode_length, state_dim, device, settings):
        if settings["hits"] not in HITS_MODES or settings["hits"] == "off":
            raise ValueError("HITSEvaluator needs env.margin.hits = log, bonus or replay")
        self.mode = settings["hits"]
        self.engage_threshold = float(settings["hitsEngageThreshold"])
        self.contact_tolerance = float(settings["hitsContactTolerance"])
        self.slip_tolerance = float(settings["hitsSlipTolerance"])
        self.post_quantile = float(settings["hitsPostQuantile"])
        self.bonus_scale = float(settings["hitsBonusScale"])
        self.progress_window = int(settings["hitsProgressWindow"])
        self.negative_tolerance = float(settings["hitsNegativeRegretTolerance"])
        self.luck_horizon = float(settings["hitsLuckHorizon"])
        self.cell_horizon = float(settings["hitsCellHorizon"])
        self.centered_scale = float(settings["hitsCenteredScale"])
        n, length = int(num_envs), int(max_episode_length) + 1
        self.num_envs, self.capacity, self.device = n, length, device
        self.state_dim = int(state_dim)
        zeros = lambda *shape: torch.zeros(*shape, device=device)
        self.state = zeros(n, length, state_dim)
        self.origin = zeros(n, length, 3)
        self.yaw = zeros(n, length)
        self.ee = zeros(n, length, 3)
        self.obj_pos = zeros(n, length, 3)
        self.obj_quat = zeros(n, length, 4)
        self.obj_in_table = zeros(n, length, 3)
        self.table_pos = zeros(n, length, 3)
        self.table_yaw = zeros(n, length)
        self.twist = zeros(n, length, 3)
        self.time = zeros(n, length)
        self.tau_priv = zeros(n, length)
        self.lifted = torch.zeros(n, length, dtype=torch.bool, device=device)
        self.collision = torch.zeros(n, length, dtype=torch.bool, device=device)
        self.length = torch.zeros(n, dtype=torch.long, device=device)
        self.valid = torch.zeros(n, dtype=torch.bool, device=device)
        window = int(settings["hitsPostWindow"])
        self.post_window = _Window(window, device)
        self.regret_window = _Window(window, device)

    # ---------------------------------------------------------------- recording
    def reset(self, env_ids):
        self.length[env_ids] = 0
        self.valid[env_ids] = True

    def record(self, env_ids, state, origin, yaw, ee, obj_pos, obj_quat, table_pos, table_quat,
               time, tau_priv, lifted, collision, twist=None):
        """Append one post-step sample per environment (after reset: the initial state).

        twist [n, 3] = the table's (body vx, body vy, yaw rate) used by tau*_priv.
        """
        slot = self.length[env_ids]
        overflow = slot >= self.capacity
        self.valid[env_ids[overflow]] = False
        slot = slot.clamp(max=self.capacity - 1)
        rotation = quat_to_matrix(table_quat)
        self.state[env_ids, slot] = state
        self.origin[env_ids, slot] = origin
        self.yaw[env_ids, slot] = yaw
        self.ee[env_ids, slot] = ee
        self.obj_pos[env_ids, slot] = obj_pos
        self.obj_quat[env_ids, slot] = obj_quat
        self.obj_in_table[env_ids, slot] = (rotation.transpose(-1, -2) @ (obj_pos - table_pos)[..., None]).squeeze(-1)
        self.table_pos[env_ids, slot] = table_pos
        self.table_yaw[env_ids, slot] = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        if twist is not None:
            self.twist[env_ids, slot] = twist
        self.time[env_ids, slot] = time
        self.tau_priv[env_ids, slot] = tau_priv
        self.lifted[env_ids, slot] = lifted
        self.collision[env_ids, slot] = collision
        self.length[env_ids] = (slot + 1).clamp(max=self.capacity)

    def pack(self, env_ids):
        """Owned packed track rows [B, capacity, track_width] (layout: track_widths)."""
        parts = (self.state[env_ids], self.origin[env_ids], self.yaw[env_ids, :, None],
                 self.time[env_ids, :, None], self.obj_pos[env_ids], self.obj_quat[env_ids],
                 self.table_pos[env_ids], self.table_yaw[env_ids, :, None], self.twist[env_ids],
                 self.lifted[env_ids, :, None].to(self.state.dtype))
        return torch.cat(parts, dim=-1)

    # ------------------------------------------------------------- c_hat, regret
    def _update_post_quantile(self, durations):
        return torch.quantile(self.post_window.add(durations), self.post_quantile)

    def regret_statistics(self, regrets=None):
        """(mean, std) of the recent eligible regrets, after adding `regrets`."""
        values = self.regret_window.add(regrets) if regrets is not None else \
            self.regret_window.values[:self.regret_window.filled]
        if values.numel() == 0:
            zero = torch.zeros((), device=self.device)
            return zero, zero + 1.
        return values.mean(), values.std(unbiased=False)

    def centered_multiplier(self, regret, mean, std):
        """Mean-preserving bonus 1 + lambda * clip((mean - R) / std, -2, 2) (doc section 9.5)."""
        z = (mean - regret) / std.clamp_min(_CENTERED_MIN_STD)
        return 1. + self.centered_scale * z.clamp(-2., 2.)

    # ------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self, env_ids, model, grasp_in_object, horizons, max_time, chunk=1024,
                 episode_ids=None):
        """Scores of episodes that succeed at this step, and log statistics.

        Call after the success flag is set and before the reset. Returns (result,
        stats): result holds eta, regret, eligible, multiplier [len(env_ids)] and,
        in replay mode, the packet of eligible episodes (None when there is none).
        Episodes that were not recorded from their reset get eta = 0, are not
        eligible and are not counted.
        """
        count = len(env_ids)
        result = {"eta": torch.zeros(count, device=self.device),
                  "regret": torch.zeros(count, device=self.device),
                  "eligible": torch.zeros(count, dtype=torch.bool, device=self.device),
                  "multiplier": torch.ones(count, device=self.device), "packet": None}
        keep = self.valid[env_ids] & (self.length[env_ids] >= 2)
        ids = env_ids[keep]
        stats = {}
        if ids.numel() == 0:
            return result, stats
        b_count, capacity = ids.numel(), self.capacity
        steps = torch.arange(capacity, device=self.device)
        n = self.length[ids]
        pad = steps[None, :] >= n[:, None]
        last = n - 1
        times = padded_times(self.time[ids], n)
        rows_b = torch.arange(b_count, device=self.device)
        time_succ = times[rows_b, last]
        cand = grasp_in_object[ids]

        # Interception t_c: first EE contact with a candidate before the first lift;
        # otherwise the closest approach before the lift (counted as a fallback).
        goals = grasp_positions_world(self.obj_pos[ids], self.obj_quat[ids], cand)  # [B, L, C, 3]
        distance = torch.linalg.vector_norm(self.ee[ids][:, :, None, :] - goals, dim=-1).min(dim=-1).values
        first_lift = _first_true(self.lifted[ids] & ~pad, last)
        before_lift = (steps[None, :] <= first_lift[:, None]) & ~pad
        within = (distance <= self.contact_tolerance) & before_lift
        closest = torch.where(before_lift, distance, torch.full_like(distance, float("inf"))).argmin(dim=1)
        contact = torch.where(within.any(dim=1), _first_true(within, last), closest)

        # Censor time t_x: contact, object slip on the table, or chassis collision.
        reference = torch.minimum(torch.ones_like(last), last)
        in_table = self.obj_in_table[ids]
        drift = torch.linalg.vector_norm(in_table - in_table[rows_b, reference][:, None, :], dim=-1)
        slip = (drift > self.slip_tolerance) & (steps[None, :] >= reference[:, None]) & ~pad
        slip_step = _first_true(slip, last)
        collision_step = _first_true(self.collision[ids] & ~pad, last)
        censor = torch.minimum(torch.minimum(contact, slip_step), torch.minimum(collision_step, last))
        censor_time = times[rows_b, censor]
        contact_time = times[rows_b, contact]

        # tau*_hind for every step up to the interception: raw (no cap) and capped
        # by the realized interception; the raw value detects T overestimates.
        row_mask = (steps[None, :] <= contact[:, None]) & ~pad
        rows = row_mask.nonzero(as_tuple=False)
        tau_raw = torch.full((b_count, capacity), float("inf"), device=self.device)
        no_cap = torch.full_like(contact_time, float("inf"))
        for start in range(0, rows.shape[0], chunk):
            part = rows[start:start + chunk]
            b, t = part[:, 0], part[:, 1]
            env = ids[b]
            tau_raw[b, t] = hindsight_intercept_times(
                model, self.state[env, t], self.origin[env, t], self.yaw[env, t], times[b, t],
                times[b], self.obj_pos[env], self.obj_quat[env], cand[b], censor_time[b],
                no_cap[b], horizons, max_time)
        cap = (contact_time[:, None] - times).clamp_min(0.)
        tau = torch.where(row_mask, torch.minimum(tau_raw, cap), torch.full_like(tau_raw, float("inf")))

        engage = _first_true(tau <= self.engage_threshold, contact)
        tau_engage = tau[rows_b, engage]
        engage_time = times[rows_b, engage]
        post = (time_succ - contact_time).clamp_min(0.)
        c_hat = self._update_post_quantile(post)
        after_engage = time_succ - engage_time
        eta = ((tau_engage + c_hat) / after_engage.clamp_min(1e-3)).clamp(0., 1.)

        scores = hindsight_scores(tau, times, engage, contact, last, c_hat, self.progress_window)
        regret = scores["regret"]
        fallback = ~within.any(dim=1)
        censored = censor < contact
        engaged = engage < contact
        pre_raw = contact_time - engage_time - tau_raw[rows_b, engage]
        negative = pre_raw < -self.negative_tolerance
        eligible = ~fallback & ~censored & engaged & ~negative
        mean, std = self.regret_statistics(regret[eligible])
        multiplier = torch.where(eligible, self.centered_multiplier(regret, mean, std), torch.ones_like(regret))
        result["eta"][keep] = eta
        result["regret"][keep] = regret
        result["eligible"][keep] = eligible
        result["multiplier"][keep] = multiplier

        luck = self.tau_priv[ids, engage] - tau_engage
        luck_exo, luck_valid = exogenous_luck(times, self.obj_pos[ids], self.obj_quat[ids], self.table_pos[ids],
                                              self.table_yaw[ids], self.twist[ids], self.origin[ids], engage,
                                              censor_time, self.luck_horizon)
        stats = {
            "HITS / successes per step": torch.tensor(float(b_count), device=self.device),
            "HITS / eta mean": eta.mean(),
            "HITS / eta p25": torch.quantile(eta, .25),
            "HITS / eta p75": torch.quantile(eta, .75),
            "HITS / eta>=0.8 fraction": (eta >= .8).float().mean(),
            "HITS / c_hat (s)": c_hat,
            "HITS / tau_hind at engage mean (s)": tau_engage.mean(),
            "HITS / engage to success mean (s)": after_engage.mean(),
            "HITS / engaged only at contact fraction": (~engaged).float().mean(),
            "HITS / contact fallback fraction": fallback.float().mean(),
            "HITS / censored by slip fraction": (slip_step < contact).float().mean(),
            "HITS / censored by collision fraction": (collision_step < contact).float().mean(),
            "HITS / luck L1 mean (s)": luck.mean(),
            "HITS / success time mean (s)": time_succ.mean(),
            "HITS / eligible fraction": eligible.float().mean(),
            "HITS / ineligible negative regret fraction": negative.float().mean(),
        }
        rho_time, rho_eta = spearman(luck, after_engage), spearman(luck, eta)
        if torch.isfinite(rho_time) and torch.isfinite(rho_eta):
            stats["HITS / spearman(L1, engage to success)"] = rho_time
            stats["HITS / spearman(L1, eta)"] = rho_eta

        chosen = eligible.nonzero(as_tuple=False).flatten()
        if chosen.numel():
            chosen_regret = regret[chosen]
            pre_rows = scores["pre_rows"][chosen]
            progress = scores["progress"][chosen]
            stats.update({
                "HITS / regret mean (s)": chosen_regret.mean(),
                "HITS / regret p25 (s)": torch.quantile(chosen_regret, .25),
                "HITS / regret p75 (s)": torch.quantile(chosen_regret, .75),
                "HITS / regret before contact mean (s)": scores["pre"][chosen].mean(),
                "HITS / progress mean": (progress * pre_rows).sum() / pre_rows.sum().clamp_min(1),
                "HITS / centered multiplier mean": multiplier[chosen].mean(),
            })
            lucky = chosen[luck_valid[chosen]]
            if lucky.numel():
                stats["HITS / luck exo mean (m)"] = luck_exo[lucky].mean()
            rho = [spearman(luck_exo[lucky], values[lucky]) for values in (after_engage, regret, eta)]
            if all(torch.isfinite(value) for value in rho):
                stats["HITS / spearman(L_exo, time)"] = rho[0]
                stats["HITS / spearman(L_exo, regret)"] = rho[1]
                stats["HITS / spearman(L_exo, eta)"] = rho[2]
            if self.mode == "replay":
                env = ids[chosen]
                result["packet"] = {
                    "env": env,
                    "episode": (episode_ids[env].clone() if episode_ids is not None
                                else torch.full_like(env, -1)),
                    "n": last[chosen],  # transitions: rows 0..n-1 act, row n is the success state
                    "track": self.pack(env),
                    "engage": engage[chosen], "contact": contact[chosen], "censor": censor[chosen],
                    "regret": chosen_regret,
                    "progress": progress[:, :capacity - 1],
                    "rank_time": time_succ[chosen] - times[chosen, 0],
                    "cell_features": cell_features(times[chosen], self.obj_pos[env], self.obj_quat[env],
                                                   self.origin[env], self.yaw[env], censor_time[chosen],
                                                   self.cell_horizon),
                    "c_hat": c_hat.detach().clone().reshape(()),
                }
        return result, stats
