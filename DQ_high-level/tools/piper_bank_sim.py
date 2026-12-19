"""Batched Isaac Gym fixture for scoring offline Piper grasp candidates.

The arm base is fixed, with ideal arm gravity compensation. The object is free
under gravity. The only state writes are at the start of each independent trial.
Import this module before torch. All distances are metres, quaternions xyzw.
"""
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from utils.d1_piper_asset import read_urdf_body_properties, restore_urdf_body_properties
from utils.d1_piper_robot import load_d1_piper_spec, ASSET_PATH
from utils.d1_piper_gripper import configure_gripper_tendon, gripper_control_settings, gripper_motor_effort

ROOT = Path(__file__).resolve().parents[1]
BASE_Z = 0.54
TABLE_Z = 0.40
DT = 0.005


def arm_asset(gym, sim, source):
    """Use the installed arm, TCP and tendon without the mobile chassis."""
    xml = ET.parse(source)
    root = xml.getroot()
    world = root.find("worldbody")
    arm = world.find(".//body[@name='piper_base_link']")
    arm.set("pos", "0 0 0")
    world.clear()
    world.append(arm)
    needed = {g.get('mesh') for g in arm.iter('geom')}
    assets = root.find('asset')
    with tempfile.TemporaryDirectory() as tmp:
        for mesh in list(assets):
            if mesh.get('name') not in needed:
                assets.remove(mesh)
            else:
                name = mesh.get("file")
                target = Path(tmp) / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.symlink_to(source.parent / name)
        xml.write(Path(tmp) / 'arm.xml')
        opts = gymapi.AssetOptions()
        opts.fix_base_link = True
        opts.disable_gravity = True
        opts.collapse_fixed_joints = False
        opts.default_dof_drive_mode = gymapi.DOF_MODE_EFFORT
        opts.thickness = 0.01
        return gym.load_asset(sim, tmp, 'arm.xml', opts)


class Fixture:
    """Each lane has the same arm and one object. Slots cycle through names."""

    def __init__(self, cfg, objects, slots, device='cuda:0'):
        self.device = torch.device(device)
        self.names = list(objects)
        self.n = slots * len(objects)
        self.gym = gymapi.acquire_gym()
        params = gymapi.SimParams()
        params.dt = DT
        params.substeps = 1
        params.up_axis = gymapi.UP_AXIS_Z
        params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        params.use_gpu_pipeline = True
        for k, v in cfg['sim']['physx'].items():
            setattr(params.physx, k, v)
        params.physx.default_buffer_size_multiplier = 5.0
        params.physx.max_gpu_contact_pairs = 1048576
        self.sim = self.gym.create_sim(self.device.index or 0, -1, gymapi.SIM_PHYSX, params)
        if self.sim is None:
            raise RuntimeError("Isaac Gym failed to create the GPU simulation")
        try:
            self._prepare(cfg, objects)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.sim is not None:
            self.gym.destroy_sim(self.sim)
            self.sim = None

    def _prepare(self, cfg, objects):
        g, sim, n = self.gym, self.sim, self.n
        spec = load_d1_piper_spec()
        self.grip = gripper_control_settings(cfg['env']['gripperControl'], spec)
        assets = cfg['env']['asset']
        base = ROOT / assets['assetRoot']
        robot = arm_asset(g, sim, base / assets['assetFileRobot'])
        configure_gripper_tendon(g, robot, self.grip['couplingStiffness'], self.grip['couplingDamping'])
        assert list(g.get_asset_dof_names(robot)) == list(spec.dof_names[-8:])
        names = g.get_asset_rigid_body_names(robot)
        self.fingers = [names.index('gripper_link1'), names.index('gripper_link2')]
        self.tcp = names.index('end_effector')
        props = g.get_asset_dof_properties(robot)
        props['driveMode'][:] = gymapi.DOF_MODE_EFFORT
        props['stiffness'][:] = props['damping'][:] = props['friction'][:] = 0.0
        for k in ('velocity', 'armature', 'effort'):
            props[k][:] = getattr(spec, k)[-8:]
        self.kp, self.kd, self.cap = [
            self.tensor(getattr(spec, k)[-8:-2]) for k in ('stiffness', 'damping', 'effort')
        ]
        body_props = read_urdf_body_properties(ASSET_PATH)
        table_opts = gymapi.AssetOptions()
        table_opts.fix_base_link = True
        table = g.create_box(sim, 0.62, 0.75, 0.10, table_opts)
        opts = gymapi.AssetOptions()
        opts.vhacd_enabled = opts.override_inertia = opts.use_mesh_materials = True
        opts.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
        cache = [
            g.load_asset(sim, str(base), entry.get('urdf', 'obj_set/' + name + '/model.urdf'), opts)
            for name, entry in objects.items()
        ]
        # B1Z1Base overrides the robot material for each environment after
        # loading it. The Level02 recipe has a fixed low and high of 0.8.
        friction = float(np.mean(cfg['env']['robotFrictionRange']))
        for asset in [table, robot] + cache:
            shapes = g.get_asset_rigid_shape_properties(asset)
            for shape in shapes:
                shape.friction = friction if asset is robot else 2.0
            g.set_asset_rigid_shape_properties(asset, shapes)

        def at(x, z):
            p = gymapi.Transform()
            p.p = gymapi.Vec3(x, 0.0, z)
            return p

        for i in range(n):
            e = g.create_env(sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 1.6), int(np.sqrt(n)))
            robot_id = g.create_actor(e, robot, at(0.0, BASE_Z), 'arm', i, 1)
            g.set_actor_dof_properties(e, robot_id, props)
            model = g.get_actor_rigid_body_properties(e, robot_id)
            restore_urdf_body_properties(model, names, body_props)
            g.set_actor_rigid_body_properties(e, robot_id, model, False)
            g.create_actor(e, table, at(0.48, TABLE_Z - 0.05), 'support', i, 0)
            g.create_actor(e, cache[i % len(cache)], at(0.40, TABLE_Z + 0.3), 'item', i, 0)
        g.prepare_sim(sim)

        def acquire(kind, *dims):
            data = getattr(g, 'acquire_' + kind + '_tensor')(sim)
            return gymtorch.wrap_tensor(data).view(n, *dims)

        self.roots = acquire('actor_root_state', 3, 13)
        self.joints = acquire('dof_state', 8, 2)
        self.rigid = acquire('rigid_body_state', len(names) + 2, 13)
        self.force = acquire('net_contact_force', len(names) + 2, 3)
        self.object_ids = torch.arange(2, 3 * n, 3, device=self.device, dtype=torch.int32)
        self.arm_ids = self.object_ids - 2
        self.torque = torch.zeros((n, 8), device=self.device)
        g.refresh_actor_root_state_tensor(sim)

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def run(self, paths, initial, tcp_goal):
        """q[env,3,6], object xyz+quat and intended TCP xyz in the arm base frame."""
        g, sim, n = self.gym, self.sim, self.n
        q = self.tensor(paths)
        goal = self.tensor(tcp_goal).clone()
        goal[:, 2] += BASE_Z
        obj = self.roots[:, 2]
        obj.zero_()
        obj[:, :7] = self.tensor(initial)
        obj[:, 2] += BASE_Z
        start = obj[:, :3].clone()
        x, v = self.joints.unbind(2)
        x[:, :6] = q[:, 0]
        x[:, 6:] = self.tensor([0.05, -0.05])
        v.zero_()
        ptr = gymtorch.unwrap_tensor
        g.set_actor_root_state_tensor_indexed(sim, ptr(self.roots), ptr(self.object_ids), n)
        g.set_dof_state_tensor_indexed(sim, ptr(self.joints), ptr(self.arm_ids), n)
        # Cap target motion at 1 rad/s, with a short settling period before closing.
        target = q[:, 0].clone()
        bad = torch.zeros(n, device=self.device, dtype=torch.bool)
        supported, hold_width = self.tensor(np.zeros((2, n)))
        hold_min = torch.full_like(supported, 10.0)

        def step(target, width):
            tau = self.kp * (target - x[:, :6]) - self.kd * v[:, :6]
            self.torque[:, :6] = torch.clamp(tau, -self.cap, self.cap)
            self.torque[:, 6:] = gripper_motor_effort(
                x[:, 6:], v[:, 6:], width, self.grip['kp'], self.grip['kd'], self.grip['effortLimit']
            )
            g.set_dof_actuation_force_tensor(sim, ptr(self.torque))
            g.simulate(sim)
            g.fetch_results(sim, True)
            g.refresh_dof_state_tensor(sim)
            g.refresh_actor_root_state_tensor(sim)
            bad.logical_or_(
                ~torch.isfinite(obj).all(1)
                | (obj[:, 7:].abs().amax(1) > 150)
                | ~torch.isfinite(x).all(1)
                | (v.abs().amax(1) > 35)
            )

        for _ in range(26):
            step(target, 0.10)
        settled = obj[:, :3].clone()
        drift = (settled - start).norm(dim=1)
        for index, frames, rest, width in ((1, 98, 25, 0.10), (2, 160, 10, 0.0)):
            source = target.clone()
            dest = q[:, index]
            for k in range(frames + rest):
                desired = source + (dest - source) * min(1.0, (k + 1) / frames)
                target.add_((desired - target).clamp(-DT, DT))
                step(target, width)
            if index == 1:
                g.refresh_rigid_body_state_tensor(sim)
                err = (self.rigid[:, self.tcp, :3] - goal).norm(dim=1)
                pushed = (obj[:, :2] - settled[:, :2]).norm(dim=1)
                for _ in range(65):
                    step(target, 0.0)
        for _ in range(90):
            step(target, 0.0)
            g.refresh_net_contact_force_tensor(sim)
            hold_min = torch.minimum(hold_min, obj[:, 2] - settled[:, 2])
            supported += (self.force[:, self.fingers].norm(dim=-1).amin(dim=-1) > 0.15).float()
            hold_width += x[:, 6] - x[:, 7]
        supported /= 90
        hold_width /= 90
        success = (
            (hold_min > 0.075)
            & (supported > 0.60)
            & (hold_width > 0.0015)
            & (drift < 0.018)
            & (pushed < 0.04)
            & (err < 0.03)
            & ~bad
        )
        return {
            k: v.cpu().numpy()
            for k, v in dict(
                success=success,
                hold=hold_min,
                contact=supported,
                hold_width=hold_width,
                drift=drift,
                error=err,
                pushed=pushed,
                bad=bad,
            ).items()
        }
