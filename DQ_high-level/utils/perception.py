"""Simulated camera perception of the D1 teacher (env.perception, utils/camera_model.py).

Every high-level step decides, per environment, whether the object pose is
measured, and what the actor sees otherwise, the way the real pipeline would:
  - visible: the object origin lies in the front (chassis) or wrist camera's
    frustum and depth range;
  - measured: visible, or held (gripper closed within 0.2 m of the object, the
    env's grasp proxy) with inHandTracking: the pose then follows the gripper;
  - only measured poses enter the relative EKF (RollingSE3Predictor.push);
  - the actor's object pose (and the 30 candidates derived from it) is the
    measurement, or during a dropout the EKF estimate at the current time
    (the last measurement until the EKF has a full history);
  - age is the time since the last measurement: clipped and scaled, it is an
    actor input; above lostTimeout the episode fails.
The critic additionally reads the true pose (env.perception.criticTruePose).
"""

import torch

from utils.camera_model import camera_coordinates, cameras_from_perception, in_frustum


class PerceptionTracker:
    """Per-environment perception state; poses are xyz/xyzw in frame A."""

    def __init__(self, num_envs, device, settings):
        self.settings = settings
        self.front_camera, self.wrist_camera = cameras_from_perception(settings)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.last_time = torch.zeros(self.num_envs, dtype=torch.float64, device=self.device)
        self.age = torch.zeros(self.num_envs, device=self.device)
        self.visible_front = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.visible_wrist = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.measured = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.estimate = torch.zeros(self.num_envs, 7, device=self.device)
        self.estimate[:, 6] = 1.
        self.last_measurement = self.estimate.clone()

    def reset(self, env_ids, true_pose, now):
        """New episode: the object is acquired at the reset (initial measurement)."""
        self.last_time[env_ids] = float(now)
        self.age[env_ids] = 0.
        self.measured[env_ids] = True
        self.visible_front[env_ids] = True
        self.visible_wrist[env_ids] = False
        self.estimate[env_ids] = true_pose
        self.last_measurement[env_ids] = true_pose

    def visibility(self, object_position, base_position, base_quaternion, ee_position, ee_quaternion):
        """(front, wrist) masks: the object origin lies in each camera's frustum and range."""
        front = in_frustum(camera_coordinates(object_position, base_position, base_quaternion,
                                              self.front_camera), self.front_camera)
        if self.wrist_camera is None:
            return front, torch.zeros_like(front)
        wrist = in_frustum(camera_coordinates(object_position, ee_position, ee_quaternion,
                                              self.wrist_camera), self.wrist_camera)
        return front, wrist

    def update(self, now, true_pose, front, wrist, holding, predictor=None):
        """One step: measurement mask, EKF pushes, age and the actor's estimate.

        true_pose [N, 7] is this step's frame-A pose; holding [N] the in-hand
        proxy. predictor (or None) is the env's RollingSE3Predictor. Returns
        the measured mask.
        """
        now = float(now)
        self.visible_front.copy_(front)
        self.visible_wrist.copy_(wrist)
        measured = front | wrist
        if self.settings["inHandTracking"]:
            measured = measured | holding
        self.measured.copy_(measured)
        self.last_time.copy_(torch.where(measured, torch.full_like(self.last_time, now), self.last_time))
        self.age.copy_((now - self.last_time).clamp_min(0.).to(self.age.dtype))
        ids = measured.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.last_measurement[ids] = true_pose[ids]
        if predictor is not None:
            if ids.numel():
                predictor.push(true_pose[ids], now, ids)
            predictor.predict(self.age)
            estimate = predictor.current_poses
        else:
            estimate = self.last_measurement
        self.estimate.copy_(torch.where(measured[:, None], true_pose, estimate))
        return measured

    def staleness(self, env_ids=None):
        """[N, 1] actor input: min(age, stalenessClip) / stalenessClip."""
        clip = self.settings["stalenessClip"]
        age = self.age if env_ids is None else self.age[env_ids]
        return (age.clamp(max=clip) / clip)[:, None]

    def lost(self):
        """Environments whose object has been unmeasured for longer than lostTimeout."""
        timeout = self.settings["lostTimeout"]
        if timeout <= 0:
            return torch.zeros_like(self.measured)
        return self.age > timeout
