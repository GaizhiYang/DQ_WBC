"""Full HITS (doc/HITS_后见截获时间自模仿_构思方案.md, part 2): learner-side replay.

The environment (utils/hits.py, utils/margin_task.py) records T's inputs and, when
an episode succeeds, publishes a packet: its track rows, hindsight regret,
per-transition progress and cell features. This module owns what PPO saw:

  ring     per environment and transition row: the newest observation frame (the
           static object-feature prefix is stored once), the sampled action and the
           reward components of HITSPPO.record_transition;
  archive  48 cells x top-K episodes with the lowest regret (or the shortest time
           for the cell-TSIL ablation), fixed slots that never move;
  rescore  every hitsRescoreInterval PPO updates: tau*_hind, regret, progress and
           the shaping potential Phi_cur with the current T;
  prepare  replay returns with the exact shaping correction -Phi_cur(s_t), value
           gaps, and up to 32 gap-proportional transitions per episode, drawn with
           a dedicated generator so the global RNG (and PPO) is untouched.

Row alignment: row j is the state after j high-level steps (row 0 = reset);
transition j acts from row j. An episode that succeeds at step n has transitions
0..n-1 and track rows 0..n.
"""

import math

import torch

from utils.hits import (_first_true, hindsight_intercept_times, hindsight_scores, padded_times,
                        privileged_intercept_times, track_width, unpack_track)

# A cell dimension whose spread is below this uses one bin (d0 m, -, u_r m/s, u_t m/s).
_MIN_SPREAD = (0.05, None, 0.02, 0.02)
_SCREEN_BATCH = 4096


def group_ranks(groups):
    """Rank of each element within its run of equal values of a sorted 1-D tensor."""
    position = torch.arange(len(groups), device=groups.device)
    boundary = torch.ones_like(groups, dtype=torch.bool)
    boundary[1:] = groups[1:] != groups[:-1]
    starts = torch.where(boundary, position, torch.zeros_like(position)).cummax(0).values
    return position - starts


def discounted_returns(rewards, gamma):
    """Reverse discounted sums [B, L] of rewards [B, L] (zero after each episode's end)."""
    steps = torch.arange(rewards.shape[1], device=rewards.device, dtype=torch.float64)
    power = float(gamma) ** steps
    weighted = rewards.double() * power
    return (weighted.flip(-1).cumsum(-1).flip(-1) / power).float()


class HITSSelection:
    """One PPO update's replay sample; states are rebuilt per minibatch."""

    def __init__(self, replay, slots, steps, returns, efficiency, stats):
        self.replay, self.slots, self.steps = replay, slots, steps
        self.returns, self.efficiency, self.stats = returns, efficiency, stats

    def __len__(self):
        return self.slots.numel()

    def get_batch(self, indices):
        slots, steps = self.slots[indices], self.steps[indices]
        return {"states": self.replay.stacked_states(slots, steps),
                "actions": self.replay.arch_act[slots, steps],
                "returns": self.returns[indices, None],
                "efficiency": self.efficiency[indices, None]}


class HITSReplay:
    def __init__(self, hits_env, observation_size, history_frames, action_size, gamma,
                 success_reward, shaping_scale, device, static_prefix_size=0, seed=0):
        settings = hits_env.margin_settings
        if settings["hits"] != "replay" or getattr(hits_env, "hits", None) is None:
            raise ValueError("HITSReplay needs an environment with env.margin.hits = replay")
        self.env = hits_env
        self.env_device = hits_env.margin_horizons.device
        self.device = torch.device(device)
        self.num_envs = int(hits_env.num_envs)
        self.frames = int(history_frames)
        if self.frames < 1 or int(observation_size) % self.frames:
            raise ValueError("HITS replay: the observation is not a whole number of history frames")
        self.frame_size = int(observation_size) // self.frames
        self.action_size = int(action_size)
        self.max_steps = int(hits_env.max_episode_length)
        self.gamma = float(gamma)
        self.success_reward = float(success_reward)
        self.shaping_scale = float(shaping_scale)
        self.rank = settings["hitsRank"]
        self.step_weight = settings["hitsStepWeight"]
        self.window = settings["hitsProgressWindow"]
        self.bins = tuple(settings["hitsCells"])
        self.num_cells = math.prod(self.bins)
        self.topk = settings["hitsTopK"]
        self.rescore_interval = settings["hitsRescoreInterval"]
        self.samples_per_trajectory = settings["hitsSamplesPerTrajectory"]
        self.warmup = settings["hitsReplayWarmup"]
        self.bin_estimate = settings["hitsBinEstimate"]
        self.engage_threshold = float(settings["hitsEngageThreshold"])
        self.centered = settings["hitsBonus"] == "centered"
        self.state_dim = int(hits_env.hits.state_dim)
        self.track_width = track_width(self.state_dim)
        self.prefix_request = max(0, min(int(static_prefix_size), self.frame_size))
        self.prefix_size, self.prefix = None, None
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

        n, length, options = self.num_envs, self.max_steps, dict(device=self.device)
        self.ring_obs = None  # [N, L, frame - prefix], allocated at the first record
        self.ring_act = torch.zeros(n, length, self.action_size, **options)
        self.ring_fix = torch.zeros(n, length, **options)
        self.ring_cmd = torch.zeros(n, length, **options)
        self.ring_episode = torch.full((n, length), -1, dtype=torch.long, **options)
        self.command_factor = 0.0

        self.bin_values = torch.zeros(self.bin_estimate, 4, **options)
        self.bin_filled = 0
        self.edges = None

        slots = self.num_cells * self.topk
        self.slot_valid = torch.zeros(slots, dtype=torch.bool, **options)
        self.slot_score = torch.full((slots,), float("inf"), **options)
        self.slot_regret = torch.zeros(slots, **options)
        self.slot_time = torch.zeros(slots, **options)
        self.slot_radial = torch.zeros(slots, **options)
        self.slot_n = torch.zeros(slots, dtype=torch.long, **options)
        self.slot_contact = torch.zeros(slots, dtype=torch.long, **options)
        self.slot_censor = torch.zeros(slots, dtype=torch.long, **options)
        self.slot_env = torch.zeros(slots, dtype=torch.long, **options)
        self.slot_age = torch.zeros(slots, dtype=torch.long, **options)
        self.arch_obs = None
        self.arch_act = torch.zeros(slots, length, self.action_size, **options)
        self.arch_fix = torch.zeros(slots, length, **options)
        self.arch_cmd = torch.zeros(slots, length, **options)
        self.arch_track = torch.zeros(slots, length + 1, self.track_width, **options)
        self.arch_progress = torch.ones(slots, length, **options)
        self.arch_phi = torch.zeros(slots, length, **options)
        self.c_hat = torch.zeros((), **options)
        self.updates = 0
        self.prefix_violation = torch.zeros((), dtype=torch.bool, **options)
        # packets' episodes, misaligned ones, admitted ones; population sum of u_r
        self.counts = torch.zeros(3, dtype=torch.long, **options)
        self.radial_sum = torch.zeros((), dtype=torch.float64, **options)
        self.radial_count = torch.zeros((), dtype=torch.long, **options)
        self.rescore_shift = torch.zeros((), **options)

    # ----------------------------------------------------------------- recording
    def _allocate(self, frame):
        prefix = self.prefix_request
        if prefix and not torch.equal(frame[:, :prefix], frame[:1, :prefix].expand(len(frame), -1)):
            print("WARNING: HITS replay: the first {} observation entries differ between environments; "
                  "storing whole frames ({:.2f} GB ring)".format(
                      prefix, self.num_envs * self.max_steps * self.frame_size * 4 / 2 ** 30))
            prefix = 0
        self.prefix_size = prefix
        self.prefix = frame[0, :prefix].clone() if prefix else None
        width = self.frame_size - prefix
        self.ring_obs = torch.zeros(self.num_envs, self.max_steps, width, device=self.device)
        self.arch_obs = torch.zeros(self.slot_valid.numel(), self.max_steps, width, device=self.device)

    @torch.no_grad()
    def record(self, states, actions, info):
        """Write transition `info["row"]` of every environment (HITSPPO.record_transition)."""
        states = states.detach().to(self.device, torch.float32)
        actions = actions.detach().to(self.device, torch.float32)
        frame = states[:, -self.frame_size:]
        if self.ring_obs is None:
            self._allocate(frame)
        prefix = self.prefix_size
        if prefix:
            self.prefix_violation |= (frame[:, :prefix] != self.prefix).any()
        row = info["row"].to(self.device, torch.long).reshape(-1)
        valid = info["valid"].to(self.device, torch.bool).reshape(-1) & (row >= 0) & (row < self.max_steps)
        safe = row.clamp(0, self.max_steps - 1)
        envs = torch.arange(self.num_envs, device=self.device)

        def put(buffer, value):
            mask = valid.view(-1, *([1] * (value.dim() - 1)))
            buffer[envs, safe] = torch.where(mask, value.to(buffer.dtype), buffer[envs, safe])

        put(self.ring_obs, frame[:, prefix:])
        put(self.ring_act, actions)
        put(self.ring_fix, info["reward_fixed"].to(self.device).reshape(-1))
        put(self.ring_cmd, info["reward_command_raw"].to(self.device).reshape(-1))
        put(self.ring_episode, info["episode_id"].to(self.device).reshape(-1))
        self.command_factor = float(info["command_factor"])
        packet = info.get("packet")
        if packet is not None:
            self._admit({name: value.to(self.device) if torch.is_tensor(value) else value
                         for name, value in packet.items()})

    # ------------------------------------------------------------------- cells
    def _estimate_edges(self, values):
        edges = []
        for dim, count in enumerate(self.bins):
            if dim == 1 or count == 1:
                edges.append(None)
                continue
            column = values[:, dim]
            if (column.max() - column.min()).item() < _MIN_SPREAD[dim]:
                edges.append(column.new_empty(0))
                continue
            quantiles = torch.arange(1, count, device=self.device, dtype=column.dtype) / count
            edges.append(torch.quantile(column, quantiles).contiguous())
        return edges

    def cell_index(self, features):
        """Cell [B] of features [B, 4] = (d0, bearing, u_r, u_t); bearing sectors are
        centered on front, left, back, right (for 4 bins)."""
        index = torch.zeros(len(features), dtype=torch.long, device=features.device)
        for dim, count in enumerate(self.bins):
            column = features[:, dim]
            if count == 1:
                bucket = torch.zeros_like(index)
            elif dim == 1:
                width = 2 * math.pi / count
                bucket = torch.floor(torch.remainder(column + width / 2, 2 * math.pi) / width).long()
                bucket = bucket.clamp(0, count - 1)
            else:
                edges = self.edges[dim]
                bucket = (torch.bucketize(column.contiguous(), edges) if edges.numel()
                          else torch.zeros_like(index))
            index = index * count + bucket
        return index

    def _collect_bins(self, features):
        take = min(len(features), self.bin_estimate - self.bin_filled)
        self.bin_values[self.bin_filled:self.bin_filled + take] = features[:take]
        self.bin_filled += take
        if self.bin_filled >= self.bin_estimate:
            self.edges = self._estimate_edges(self.bin_values)

    # ----------------------------------------------------------------- archive
    def _insert(self, cells, scores):
        """Fixed-slot top-K per cell (lower score is better; ties keep the archived one).

        Returns (slots, chosen): the slots of the admitted candidates and their
        indices into cells / scores.
        """
        k = self.topk
        old = self.slot_valid.nonzero(as_tuple=False).flatten()
        pool_cells = torch.cat((old // k, cells))
        pool_scores = torch.cat((self.slot_score[old], scores))
        newness = torch.cat((torch.zeros_like(old), torch.ones_like(cells)))
        order = torch.arange(len(pool_cells), device=self.device)
        for key in (newness, pool_scores, pool_cells):  # least significant key first
            order = order[torch.argsort(key[order], stable=True)]
        kept = torch.zeros(len(pool_cells), dtype=torch.bool, device=self.device)
        kept[order[group_ranks(pool_cells[order]) < k]] = True
        self.slot_valid[old[~kept[:len(old)]]] = False
        chosen = kept[len(old):].nonzero(as_tuple=False).flatten()
        if not chosen.numel():
            return chosen, chosen
        chosen = chosen[torch.argsort(cells[chosen], stable=True)]
        chosen_cells = cells[chosen]
        local = torch.arange(k, device=self.device)
        free = torch.where(~self.slot_valid.view(-1, k), local[None, :], torch.full_like(local[None, :], k))
        free = free.sort(dim=-1).values
        slots = chosen_cells * k + free[chosen_cells, group_ranks(chosen_cells)]
        self.slot_valid[slots] = True
        self.slot_score[slots] = scores[chosen]
        return slots, chosen

    @torch.no_grad()
    def _admit(self, packet):
        env, n = packet["env"], packet["n"]
        if not env.numel():
            return
        self.counts[0] += env.numel()
        steps = torch.arange(self.max_steps, device=self.device)
        rows = steps[None, :] < n[:, None]
        aligned = (((self.ring_episode[env] == packet["episode"][:, None]) | ~rows).all(dim=1)
                   & (n >= 1) & (n <= self.max_steps))
        self.counts[1] += (~aligned).sum()
        keep = aligned.nonzero(as_tuple=False).flatten()
        if not keep.numel():
            return
        features = packet["cell_features"][keep]
        self.radial_sum += features[:, 2].double().sum()
        self.radial_count += keep.numel()
        self.c_hat = packet["c_hat"].reshape(()).to(self.device)
        if self.edges is None:
            self._collect_bins(features)
            if self.edges is None:
                return
        score = packet["regret"] if self.rank == "regret" else packet["rank_time"]
        slots, chosen = self._insert(self.cell_index(features), score[keep])
        if not chosen.numel():
            return
        source = keep[chosen]
        source_env = env[source]
        self.arch_obs[slots] = self.ring_obs[source_env]
        self.arch_act[slots] = self.ring_act[source_env]
        self.arch_fix[slots] = self.ring_fix[source_env]
        self.arch_cmd[slots] = self.ring_cmd[source_env]
        self.arch_track[slots] = packet["track"][source]
        self.arch_progress[slots] = packet["progress"][source]
        self.slot_regret[slots] = packet["regret"][source]
        self.slot_time[slots] = packet["rank_time"][source]
        self.slot_radial[slots] = packet["cell_features"][source, 2]
        self.slot_n[slots] = n[source]
        self.slot_contact[slots] = packet["contact"][source]
        self.slot_censor[slots] = packet["censor"][source]
        self.slot_env[slots] = source_env
        self.slot_age[slots] = self.updates
        self.arch_phi[slots] = self._potentials(slots)
        self.counts[2] += chosen.numel()

    def _to_env(self, tensor):
        return tensor.to(self.env_device)

    @torch.no_grad()
    def _potentials(self, slots):
        """Phi_cur [B, L] of the transition rows (doc section 9.3), with the current T."""
        count, length = slots.numel(), self.max_steps
        phi = torch.zeros(count, length, device=self.device)
        if self.shaping_scale == 0 or not count:
            return phi
        env = self.env
        track = unpack_track(self._to_env(self.arch_track[slots]), self.state_dim)
        n = self._to_env(self.slot_n[slots])
        steps = torch.arange(length, device=self.env_device)
        rows = (steps[None, :] < n[:, None]).nonzero(as_tuple=False)
        grasp = env.margin_grasp_in_object[self._to_env(self.slot_env[slots])]
        model, max_time = env._margin_query_model(), env.margin_intercept_max_time
        result = torch.zeros(count, length, device=self.env_device)
        for start in range(0, rows.shape[0], env.margin_chunk):
            b, t = rows[start:start + env.margin_chunk].unbind(-1)
            tau = privileged_intercept_times(
                model, track["state"][b, t], track["origin"][b, t], track["yaw"][b, t],
                track["obj_pos"][b, t], track["obj_quat"][b, t], track["table_pos"][b, t],
                track["table_yaw"][b, t], track["twist"][b, t], grasp[b], env.margin_horizons, max_time)
            result[b, t] = torch.where(track["lifted"][b, t], torch.ones_like(tau), 1.0 - tau / max_time)
        return result.to(self.device)

    @torch.no_grad()
    def rescore(self):
        """tau*_hind, regret, progress (and the ranking score) and Phi_cur with the current T."""
        slots = self.slot_valid.nonzero(as_tuple=False).flatten()
        if not slots.numel():
            return
        env = self.env
        count, capacity = slots.numel(), self.max_steps + 1
        track = unpack_track(self._to_env(self.arch_track[slots]), self.state_dim)
        n = self._to_env(self.slot_n[slots])
        contact = self._to_env(self.slot_contact[slots])
        censor = self._to_env(self.slot_censor[slots])
        times = padded_times(track["time"], n + 1)
        rows_b = torch.arange(count, device=self.env_device)
        censor_time, contact_time = times[rows_b, censor], times[rows_b, contact]
        steps = torch.arange(capacity, device=self.env_device)
        rows = (steps[None, :] <= contact[:, None]).nonzero(as_tuple=False)
        grasp = env.margin_grasp_in_object[self._to_env(self.slot_env[slots])]
        model = env._margin_query_model()
        tau = torch.full((count, capacity), float("inf"), device=self.env_device)
        for start in range(0, rows.shape[0], env.margin_chunk):
            b, t = rows[start:start + env.margin_chunk].unbind(-1)
            tau[b, t] = hindsight_intercept_times(
                model, track["state"][b, t], track["origin"][b, t], track["yaw"][b, t], times[b, t],
                times[b], track["obj_pos"][b], track["obj_quat"][b], grasp[b], censor_time[b],
                contact_time[b], env.margin_horizons, env.margin_intercept_max_time)
        engage = _first_true(tau <= self.engage_threshold, contact)
        scores = hindsight_scores(tau, times, engage, contact, n, self._to_env(self.c_hat), self.window)
        regret = scores["regret"].to(self.device)
        self.rescore_shift = (regret - self.slot_regret[slots]).abs().mean()
        self.slot_regret[slots] = regret
        self.arch_progress[slots] = scores["progress"][:, :self.max_steps].to(self.device)
        if self.rank == "regret":
            self.slot_score[slots] = regret
        self.arch_phi[slots] = self._potentials(slots)

    def begin_update(self):
        """Once per PPO update, before prepare(): checks, the update counter, rescoring."""
        if bool(self.prefix_violation):
            raise ValueError("HITS replay: the static observation prefix changed during training; "
                             "set static_prefix_size=0 (whole frames)")
        self.updates += 1
        if self.updates % self.rescore_interval == 0:
            self.rescore()

    # ----------------------------------------------------------------- sampling
    def stacked_states(self, slots, steps):
        """Observations [B, frames * frame] of archived transitions, oldest frame first;
        frames before the reset repeat the first one (utils/observation_history.py)."""
        offsets = torch.arange(1 - self.frames, 1, device=self.device)
        index = (steps[:, None] + offsets[None, :]).clamp_min(0)
        frames = self.arch_obs[slots[:, None], index]
        if self.prefix_size:
            prefix = self.prefix.expand(len(slots), self.frames, self.prefix_size)
            frames = torch.cat((prefix, frames), dim=-1)
        return frames.reshape(len(slots), -1)

    def _success_multiplier(self, slots):
        if not self.centered:
            return torch.ones(slots.numel(), device=self.device)
        hits = self.env.hits
        mean, std = hits.regret_statistics()
        return hits.centered_multiplier(self._to_env(self.slot_regret[slots]), mean, std).to(self.device)

    def _trajectory_efficiency(self, slots):
        """cell-TSIL: min(fastest archived time in the cell / this episode's time, 1)."""
        cells = slots // self.topk
        time = self.slot_time[slots]
        best = torch.full((self.num_cells,), float("inf"), device=self.device)
        best = best.scatter_reduce(0, cells, time, reduce="amin")
        return (best[cells] / time.clamp_min(1e-6)).clamp(max=1.)

    def returns(self, slots):
        """Replay returns [B, L] in task-reward units (zero after each episode)."""
        length = self.max_steps
        steps = torch.arange(length, device=self.device)
        n = self.slot_n[slots]
        valid = steps[None, :] < n[:, None]
        rewards = self.arch_fix[slots] + self.command_factor * self.arch_cmd[slots]
        rows = torch.arange(slots.numel(), device=self.device)
        rewards[rows, n - 1] += self.success_reward * self._success_multiplier(slots)
        rewards = torch.where(valid, rewards, torch.zeros_like(rewards))
        result = discounted_returns(rewards, self.gamma) - self.shaping_scale * self.arch_phi[slots]
        return torch.where(valid, result, torch.zeros_like(result)), valid

    @torch.no_grad()
    def prepare(self, screen_gap):
        """The replay sample of one PPO update, or None during warmup.

        screen_gap(raw_states [M, obs], returns [M, 1]) -> [G - V]_+ [M] in the
        critic's normalized units.
        """
        slots = self.slot_valid.nonzero(as_tuple=False).flatten()
        count = slots.numel()
        if count < self.warmup:
            return None
        returns, valid = self.returns(slots)
        flat = valid.nonzero(as_tuple=False)
        gaps = torch.zeros_like(returns)
        for start in range(0, flat.shape[0], _SCREEN_BATCH):
            b, t = flat[start:start + _SCREEN_BATCH].unbind(-1)
            gap = screen_gap(self.stacked_states(slots[b], t), returns[b, t, None])
            gaps[b, t] = gap.detach().to(self.device, torch.float32).reshape(-1).clamp_min(0.)
        if not bool(torch.isfinite(gaps).all()):
            raise ValueError("HITS replay: non-finite value gaps")
        # Independent exponential races: gap-proportional sampling without replacement.
        noise = torch.empty_like(gaps).exponential_(generator=self.generator)
        keys = gaps.log() - noise.clamp_min(torch.finfo(gaps.dtype).tiny).log()
        choices = keys.topk(min(self.samples_per_trajectory, self.max_steps), dim=-1).indices
        positive = gaps.gather(1, choices) > 0
        trajectory = torch.arange(count, device=self.device)[:, None].expand_as(choices)[positive]
        step = choices[positive]
        if self.step_weight == "progress":
            efficiency = 1. + self.arch_progress[slots[trajectory], step]
        else:
            efficiency = 1. + self._trajectory_efficiency(slots)[trajectory]
        stats = {"transitions": float(step.numel()), "positive fraction": float((gaps > 0).sum()) / max(flat.shape[0], 1),
                 "dataset transitions": float(flat.shape[0])}
        return HITSSelection(self, slots[trajectory], step, returns[trajectory, step], efficiency, stats)

    # ---------------------------------------------------------------- logging
    def stats(self):
        """Archive diagnostics, one device-to-host transfer."""
        valid = self.slot_valid
        count = valid.sum()
        safe = count.clamp_min(1).float()
        cells = valid.view(self.num_cells, self.topk).any(dim=1).sum()
        values = torch.stack((
            count.float(), cells.float(),
            (self.slot_regret * valid).sum() / safe,
            ((self.updates - self.slot_age).float() * valid).sum() / safe,
            (self.slot_radial * valid).sum() / safe,
            (self.radial_sum / self.radial_count.clamp_min(1)).float(),
            self.rescore_shift.float(),
            self.counts[0].float(), self.counts[1].float(), self.counts[2].float(),
            self.c_hat.float())).cpu().tolist()
        names = ("trajectories", "cells filled", "regret mean (s)", "age mean (updates)", "u_r mean",
                 "population u_r mean", "rescore shift mean (s)", "packets", "misaligned", "admitted",
                 "c_hat (s)")
        result = dict(zip(names, values))
        result["edges fixed"] = float(self.edges is not None)
        return result
