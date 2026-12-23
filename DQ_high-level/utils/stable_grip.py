"""Batched Level01/02 grip timers and per-episode reward records."""
import torch


class StableGrip:
    def __init__(self, num_envs, device, settings, low_dt):
        self.force = settings["forceThreshold"]
        self.height = settings["clearanceThreshold"]
        self.duration = settings["holdSeconds"]
        self.low_dt = low_dt
        # D1's 50 Hz period is represented as 0.01999999955... in Gym.
        # Comparing ticks avoids losing a step at an exact threshold on GPU.
        self.target_ticks = self.duration * round(1. / low_dt)
        self.pinched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.valid = torch.zeros_like(self.pinched)
        self.pinch_ticks = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.hold_ticks = torch.zeros_like(self.pinch_ticks)
        self.hold_seconds = torch.zeros(num_envs, device=device)
        self.best_seconds = torch.zeros_like(self.hold_seconds)
        self.best_grip = torch.zeros_like(self.hold_seconds)
        self.lift = torch.zeros_like(self.hold_seconds)
        self.best_lift = torch.zeros_like(self.hold_seconds)
        self.grip_gain = torch.zeros_like(self.hold_seconds)
        self.lift_gain = torch.zeros_like(self.hold_seconds)

    def reset(self, ids):
        for field in (self.pinched, self.valid, self.pinch_ticks, self.hold_ticks, self.hold_seconds,
                      self.best_seconds, self.best_grip, self.lift, self.best_lift, self.grip_gain,
                      self.lift_gain):
            field[ids] = 0

    def update(self, force_y, clearance, ticks, interrupted, completed):
        """Once per high-level step. The first valid sample starts a clock at zero."""
        pinched = ((force_y[:, 0] < -self.force) & (force_y[:, 1] > self.force)
                   & ~interrupted & ~completed)
        valid = pinched & (clearance >= self.height)
        # Credit only intervals bounded by two consecutive qualifying samples.
        continued = pinched & self.pinched
        # Count the actual 7 or 8 controller ticks instead of accumulating rounded seconds.
        self.pinch_ticks[:] = torch.where(continued, self.pinch_ticks + ticks, 0)
        self.hold_ticks[:] = torch.where(valid & self.valid, self.hold_ticks + ticks, 0)
        self.hold_seconds[:] = self.hold_ticks * self.low_dt
        self.best_seconds[:] = torch.maximum(self.best_seconds, self.hold_seconds)
        self.pinched[:] = pinched
        self.valid[:] = valid

        # These increments telescope to at most one per term, even after a regrasp.
        grip = (self.pinch_ticks / self.target_ticks).clamp(max=1.)
        self.lift[:] = torch.where(continued, (clearance / self.height).clamp(0., 1.), 0.)
        self.grip_gain[:] = (grip - self.best_grip).clamp_min(0.)
        self.lift_gain[:] = (self.lift - self.best_lift).clamp_min(0.)
        self.best_grip[:] = torch.maximum(self.best_grip, grip)
        self.best_lift[:] = torch.maximum(self.best_lift, self.lift)
        return valid & (self.hold_ticks >= self.target_ticks)
