"""HITS-lite: hindsight interception-time efficiency (doc/HITS_后见截获时间自模仿_构思方案.md, part 1).

R-online queries T forward on the constant-twist table future (tau*_priv, the
shaping potential). HITS queries the same T backward on the object trajectory
that was actually recorded, once an episode succeeds:

  tau*_hind(s_t) = min(first h with min_c T(s_t, g_c^real(t + h)) <= h,
                       time(t_c) - time(t))

t_c is the recorded interception (the EE first within the contact tolerance of
a grasp candidate). Futures are used only up to the censor time t_x: the first
of t_c, object slip on the table, and a chassis-table collision, so that the
recorded object motion is still independent of the robot's actions.

Episode efficiency, measured from the engagement step t_e (first tau*_hind <=
engageThreshold) so that dawdling before engagement is not rewarded:

  eta = min((tau*_hind(s_e) + c_hat) / (time(t_succ) - time(t_e)), 1)

c_hat is a low quantile of the post-interception duration time(t_succ) -
time(t_c) over recent successes. "log" mode only records eta; "bonus" mode
multiplies the success reward by (1 + bonusScale * eta). Training-only: the
actor's observations are unchanged. Pure torch, no Isaac Gym.
"""

import torch

from modules.reachability import grasp_positions_world, intercept_time, quat_to_matrix, to_query_frame
from utils.config import HITS_MODES
# Margins of horizons beyond the censor time: never reached, so tau* uses the
# earlier horizons or the realized interception time.
_UNAVAILABLE_MARGIN = -1.0e3
_PAD_TIME = 1.0e6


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


@torch.no_grad()
def hindsight_intercept_times(model, states, origins, yaws, row_times, track_times, track_pos,
                              track_quat, grasp_in_object, censor_times, contact_times, horizons,
                              max_time):
    """tau*_hind [M] for M rows, each a recorded step of one episode.

    states [M, S], origins [M, 3], yaws [M] and row_times [M] describe the row's
    step; track_times [M, L], track_pos [M, L, 3], track_quat [M, L, 4] are its
    episode's recorded object track; grasp_in_object [M, C, 4, 4]; censor_times
    and contact_times [M] in episode seconds; horizons [H] start at 0.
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


class HITSEvaluator:
    """Per-environment episode recorder and the success-time efficiency eta."""

    def __init__(self, num_envs, max_episode_length, state_dim, device, settings):
        if settings["hits"] not in HITS_MODES or settings["hits"] == "off":
            raise ValueError("HITSEvaluator needs env.margin.hits = log or bonus")
        self.mode = settings["hits"]
        self.engage_threshold = float(settings["hitsEngageThreshold"])
        self.contact_tolerance = float(settings["hitsContactTolerance"])
        self.slip_tolerance = float(settings["hitsSlipTolerance"])
        self.post_quantile = float(settings["hitsPostQuantile"])
        self.bonus_scale = float(settings["hitsBonusScale"])
        n, length = int(num_envs), int(max_episode_length) + 1
        self.num_envs, self.capacity, self.device = n, length, device
        zeros = lambda *shape: torch.zeros(*shape, device=device)
        self.state = zeros(n, length, state_dim)
        self.origin = zeros(n, length, 3)
        self.yaw = zeros(n, length)
        self.ee = zeros(n, length, 3)
        self.obj_pos = zeros(n, length, 3)
        self.obj_quat = zeros(n, length, 4)
        self.obj_in_table = zeros(n, length, 3)
        self.time = zeros(n, length)
        self.tau_priv = zeros(n, length)
        self.lifted = torch.zeros(n, length, dtype=torch.bool, device=device)
        self.collision = torch.zeros(n, length, dtype=torch.bool, device=device)
        self.length = torch.zeros(n, dtype=torch.long, device=device)
        self.valid = torch.zeros(n, dtype=torch.bool, device=device)
        window = int(settings["hitsPostWindow"])
        self.post_durations = zeros(window)
        self.post_filled = 0
        self.post_head = 0

    # ---------------------------------------------------------------- recording
    def reset(self, env_ids):
        self.length[env_ids] = 0
        self.valid[env_ids] = True

    def record(self, env_ids, state, origin, yaw, ee, obj_pos, obj_quat, table_pos, table_quat,
               time, tau_priv, lifted, collision):
        """Append one post-step sample per environment (after reset: the initial state)."""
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
        self.time[env_ids, slot] = time
        self.tau_priv[env_ids, slot] = tau_priv
        self.lifted[env_ids, slot] = lifted
        self.collision[env_ids, slot] = collision
        self.length[env_ids] = (slot + 1).clamp(max=self.capacity)

    # ------------------------------------------------------------------ c_hat
    def _update_post_quantile(self, durations):
        window = self.post_durations.numel()
        durations = durations[-window:]
        count = durations.numel()
        index = (self.post_head + torch.arange(count, device=self.device)) % window
        self.post_durations[index] = durations
        self.post_head = (self.post_head + count) % window
        self.post_filled = min(self.post_filled + count, window)
        return torch.quantile(self.post_durations[:self.post_filled], self.post_quantile)

    # ------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self, env_ids, model, grasp_in_object, horizons, max_time, chunk=1024):
        """eta [len(env_ids)] of episodes that succeed at this step, and log statistics.

        Call after the success flag is set and before the reset. Episodes that
        were not recorded from their reset get eta = 0 and are not counted.
        """
        eta_out = torch.zeros(len(env_ids), device=self.device)
        keep = self.valid[env_ids] & (self.length[env_ids] >= 2)
        ids = env_ids[keep]
        stats = {}
        if ids.numel() == 0:
            return eta_out, stats
        b_count, capacity = ids.numel(), self.capacity
        steps = torch.arange(capacity, device=self.device)
        n = self.length[ids]
        pad = steps[None, :] >= n[:, None]
        last = n - 1
        times = torch.where(pad, _PAD_TIME + steps[None, :].to(torch.float32), self.time[ids])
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

        # tau*_hind for every step up to the interception.
        rows = ((steps[None, :] <= contact[:, None]) & ~pad).nonzero(as_tuple=False)
        tau = torch.full((b_count, capacity), float("inf"), device=self.device)
        for start in range(0, rows.shape[0], chunk):
            part = rows[start:start + chunk]
            b, t = part[:, 0], part[:, 1]
            env = ids[b]
            tau[b, t] = hindsight_intercept_times(
                model, self.state[env, t], self.origin[env, t], self.yaw[env, t], times[b, t],
                times[b], self.obj_pos[env], self.obj_quat[env], cand[b], censor_time[b],
                contact_time[b], horizons, max_time)

        engage = _first_true(tau <= self.engage_threshold, contact)
        tau_engage = tau[rows_b, engage]
        engage_time = times[rows_b, engage]
        post = (time_succ - contact_time).clamp_min(0.)
        c_hat = self._update_post_quantile(post)
        after_engage = time_succ - engage_time
        eta = ((tau_engage + c_hat) / after_engage.clamp_min(1e-3)).clamp(0., 1.)
        eta_out[keep] = eta

        luck = self.tau_priv[ids, engage] - tau_engage
        stats = {
            "HITS / successes per step": torch.tensor(float(b_count), device=self.device),
            "HITS / eta mean": eta.mean(),
            "HITS / eta p25": torch.quantile(eta, .25),
            "HITS / eta p75": torch.quantile(eta, .75),
            "HITS / eta>=0.8 fraction": (eta >= .8).float().mean(),
            "HITS / c_hat (s)": c_hat,
            "HITS / tau_hind at engage mean (s)": tau_engage.mean(),
            "HITS / engage to success mean (s)": after_engage.mean(),
            "HITS / engaged only at contact fraction": (engage == contact).float().mean(),
            "HITS / contact fallback fraction": (~within.any(dim=1)).float().mean(),
            "HITS / censored by slip fraction": (slip_step < contact).float().mean(),
            "HITS / censored by collision fraction": (collision_step < contact).float().mean(),
            "HITS / luck L1 mean (s)": luck.mean(),
            "HITS / success time mean (s)": time_succ.mean(),
        }
        rho_time, rho_eta = spearman(luck, after_engage), spearman(luck, eta)
        if torch.isfinite(rho_time) and torch.isfinite(rho_eta):
            stats["HITS / spearman(L1, engage to success)"] = rho_time
            stats["HITS / spearman(L1, eta)"] = rho_eta
        return eta_out, stats
