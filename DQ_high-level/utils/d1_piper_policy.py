"""D1 + Piper locomotion policy's ONNX contract, without an Isaac Gym dependency.

The source run exports ``obs: [1,57]`` and ``obs_history: [1,285]``. Its
DreamWaq wrapper takes the newest of six frames as obs and flattens the preceding
five oldest first. There is no observation normalizer in this graph; its two
RandomNormalLike latent draws ARE part of inference and are retained by default.

Only loading requires ``onnx``. The supported ONNX operators execute directly in
PyTorch on the requested device, so even a fixed-batch export supports thousands
of parallel environments without copying observations or actions through CPU.

Source: d1_piper_amp_locomani, run 2026-11-29_21-36-36_fixed_stand_forward,
params/env.yaml + agent.yaml; dream_waq/utils/exporter.py;
dreamwaq_amp/env/vecenv_wrapper.py. All orders below are policy order, NOT URDF
order. The base policy deliberately excludes the arm joints and arm goals.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


D1_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for joint in ("hip", "thigh", "calf", "foot")
)
D1_WHEEL_INDICES = (3, 7, 11, 15)
D1_LEG_INDICES = tuple(i for i in range(16) if i not in D1_WHEEL_INDICES)
D1_DEFAULT_JOINT_POS = (
    0.0, 0.8, -1.6, 0.0, 0.0, 0.8, -1.6, 0.0,
    0.0, 1.0, -1.6, 0.0, 0.0, 1.0, -1.6, 0.0,
)
D1_ACTION_SCALES = (0.125, 0.25, 0.25, 5.0) * 4
D1_OBSERVATION_DIM = 57
D1_HISTORY_FRAMES = 5
D1_HISTORY_DIM = D1_OBSERVATION_DIM * D1_HISTORY_FRAMES
D1_ACTION_DIM = 16
D1_CONTROL_DT = 0.02
D1_OBSERVATION_SLICES = {
    "base_ang_vel": slice(0, 3),
    "projected_gravity": slice(3, 6),
    "velocity_commands": slice(6, 9),
    "joint_pos": slice(9, 25),
    "joint_vel": slice(25, 41),
    "last_actions": slice(41, 57),
}


def _batch_tensor(value, width, like, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.shape != (like.shape[0], width):
        raise ValueError(f"{name} must have shape ({like.shape[0]}, {width})")
    if value.device != like.device or value.dtype != like.dtype:
        raise ValueError(f"{name} must share the input device and dtype")
    return value


def _default_tensor(value, like, name):
    value = torch.as_tensor(value, device=like.device, dtype=like.dtype)
    if value.shape not in ((16,), (1, 16), like.shape):
        raise ValueError(f"{name} must have shape (16,), (1,16), or {tuple(like.shape)}")
    return value


@torch.no_grad()
def build_d1_policy_observation(
    base_ang_vel_b, projected_gravity_b, velocity_commands, joint_pos, joint_vel,
    last_raw_actions, default_joint_pos, default_joint_vel=None, *, noise=False,
):
    """Build the run's 57-D observation in FL/FR/RL/RR interleaved joint order.

    Angular velocity and gravity are expressed in the FULL body rotation frame;
    velocity commands mean vx, vy, yaw-rate (not the B1 pitch command). Wheel
    position residuals are zeroed before optional source-run uniform noise.
    Joint velocities have scale 1.0; last actions are unscaled raw policy outputs.
    Training noise is optional and disabled for deployment inference.
    """
    if not isinstance(joint_pos, torch.Tensor) or joint_pos.ndim != 2 or joint_pos.shape[1] != 16:
        raise ValueError("joint_pos must have shape (N,16)")
    if not joint_pos.is_floating_point():
        raise ValueError("D1 observations require floating point tensors")
    _batch_tensor(base_ang_vel_b, 3, joint_pos, "base_ang_vel_b")
    _batch_tensor(projected_gravity_b, 3, joint_pos, "projected_gravity_b")
    _batch_tensor(velocity_commands, 3, joint_pos, "velocity_commands")
    _batch_tensor(joint_vel, 16, joint_pos, "joint_vel")
    _batch_tensor(last_raw_actions, 16, joint_pos, "last_raw_actions")
    default_pos = _default_tensor(default_joint_pos, joint_pos, "default_joint_pos")
    default_vel = (0.0 if default_joint_vel is None else
                   _default_tensor(default_joint_vel, joint_vel, "default_joint_vel"))
    position_residual = joint_pos - default_pos
    position_residual[:, D1_WHEEL_INDICES] = 0.0
    obs = torch.cat((base_ang_vel_b, projected_gravity_b, velocity_commands,
                     position_residual, joint_vel - default_vel, last_raw_actions), dim=-1)
    if noise:
        amplitudes = obs.new_tensor((0.2,) * 3 + (0.05,) * 3 + (0.0,) * 3
                                    + (0.01,) * 16 + (1.5,) * 16 + (0.0,) * 16)
        obs = obs + (torch.rand_like(obs) * 2.0 - 1.0) * amplitudes
    return obs.clamp(-100.0, 100.0)


@torch.no_grad()
def process_d1_actions(raw_actions, default_joint_pos, default_joint_vel=None):
    """Return position and velocity targets, both [N,16] in policy joint order.

    Legs use position targets, wheels use velocity targets. Unused targets stay
    at their defaults. Isaac Lab clips AFTER scale+offset, not the raw action;
    last_action observation must keep raw_actions rather than these targets.
    """
    if not isinstance(raw_actions, torch.Tensor) or raw_actions.ndim != 2 or raw_actions.shape[1] != 16:
        raise ValueError("raw_actions must have shape (N,16)")
    default_pos = _default_tensor(default_joint_pos, raw_actions, "default_joint_pos")
    default_vel = (torch.zeros_like(raw_actions) if default_joint_vel is None else
                   _default_tensor(default_joint_vel, raw_actions, "default_joint_vel"))
    scaled = raw_actions * raw_actions.new_tensor(D1_ACTION_SCALES)
    position = default_pos.expand_as(raw_actions).clone()
    velocity = default_vel.expand_as(raw_actions).clone()
    position[:, D1_LEG_INDICES] = (scaled + default_pos)[:, D1_LEG_INDICES].clamp(-100.0, 100.0)
    velocity[:, D1_WHEEL_INDICES] = (scaled + default_vel)[:, D1_WHEEL_INDICES].clamp(-100.0, 100.0)
    return position, velocity


@torch.no_grad()
def clip_d1_motor_effort(torque, joint_velocity, effort_limit, velocity_limit,
                         saturation_effort=None):
    """Isaac Lab DCMotor torque-speed clipping (no friction force added).

    ``effort_limit``, ``velocity_limit`` and optional ``saturation_effort`` are
    positive per-joint scalars/vectors broadcastable to [N,16]. This function
    clips motor effort only. Passive joint friction has different semantics in
    Isaac Sim 5 and Gym; its backend treatment is defined by the robot adapter.
    The source run uses saturation_effort=effort_limit.
    """
    if torque.ndim != 2 or joint_velocity.shape != torque.shape:
        raise ValueError("torque and joint_velocity must share shape (N,joints)")
    if joint_velocity.device != torque.device or joint_velocity.dtype != torque.dtype:
        raise ValueError("torque and joint_velocity must share device and dtype")
    effort = torch.as_tensor(effort_limit, device=torque.device, dtype=torque.dtype)
    speed = torch.as_tensor(velocity_limit, device=torque.device, dtype=torque.dtype)
    saturation = (effort if saturation_effort is None else
                  torch.as_tensor(saturation_effort, device=torque.device, dtype=torque.dtype))
    speed_at_effort_limit = speed * (1.0 + effort / saturation)
    clipped_speed = torch.maximum(torch.minimum(joint_velocity, speed_at_effort_limit),
                                  -speed_at_effort_limit)
    maximum = torch.minimum(saturation * (1.0 - clipped_speed / speed), effort)
    minimum = torch.maximum(saturation * (-1.0 - clipped_speed / speed), -effort)
    return torch.maximum(torch.minimum(torque, maximum), minimum)


class D1PiperHistory:
    """Six raw frames, with five preceding frames passed to the encoder.

    Call push ONCE per 0.02 s low-level decision, not per physics substep or
    high-level action. reset marks selected rows to fill with their next frame,
    matching Isaac Lab CircularBuffer's first-append behavior.
    """
    def __init__(self, num_envs, device="cpu", dtype=torch.float32):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        self.buffer = torch.zeros((num_envs, 6, 57), device=device, dtype=dtype)
        self._fresh = torch.ones(num_envs, device=device, dtype=torch.bool)

    def reset(self, env_ids=None):
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    @torch.no_grad()
    def push(self, obs, reset_ids=None):
        _batch_tensor(obs, 57, self.buffer[:, 0], "obs")
        if reset_ids is not None:
            self.reset(reset_ids)
        shifted = torch.cat((self.buffer[:, 1:], obs[:, None, :]), dim=1)
        self.buffer = torch.where(self._fresh[:, None, None], obs[:, None, :], shifted)
        self._fresh.zero_()
        return obs, self.buffer[:, :-1].reshape(obs.shape[0], 285)


class D1PiperPolicy(nn.Module):
    """Frozen, GPU-native execution of the supplied fixed-batch ONNX graph.

    Supported operations are deliberately limited to those used by this export.
    Unknown operations, attributes, shapes or dtypes fail during loading instead
    of silently changing the policy. Default inference retains stochastic latent
    sampling. ``stochastic_latent=False`` uses posterior means, for explicit
    deterministic comparisons and numerical validation only.
    """
    _SUPPORTED = {"Gemm", "Elu", "Constant", "Mul", "Add", "Exp", "RandomNormalLike", "Concat"}
    _ATTRIBUTES = {
        "Gemm": {"alpha", "beta", "transA", "transB"}, "Elu": {"alpha"},
        "Constant": {"value"}, "Mul": set(), "Add": set(), "Exp": set(),
        "RandomNormalLike": {"dtype", "mean", "scale"}, "Concat": {"axis"},
    }

    def __init__(self, onnx_path, device="cpu", stochastic_latent=True):
        super().__init__()
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError as exc:
            raise ImportError("Loading a D1 ONNX policy requires the 'onnx' package; inference uses PyTorch only") from exc
        model = onnx.load(str(Path(onnx_path)))
        onnx.checker.check_model(model)
        graph = model.graph
        initializers = {tensor.name for tensor in graph.initializer}
        graph_inputs = [value for value in graph.input if value.name not in initializers]
        if [value.name for value in graph_inputs] != ["obs", "obs_history"]:
            raise ValueError("Expected ONNX inputs obs and obs_history in that order")
        for value, expected in zip(graph_inputs, (57, 285)):
            dims = value.type.tensor_type.shape.dim
            if len(dims) != 2 or dims[1].dim_value != expected or value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise ValueError(f"ONNX input {value.name} must be float32 [batch,{expected}]")
        if len(graph.output) != 1 or graph.output[0].name != "actions":
            raise ValueError("Expected one ONNX output named actions")
        output = graph.output[0]
        if (len(output.type.tensor_type.shape.dim) != 2
                or output.type.tensor_type.shape.dim[1].dim_value != 16
                or output.type.tensor_type.elem_type != onnx.TensorProto.FLOAT):
            raise ValueError("ONNX output actions must be float32 [batch,16]")
        self.onnx_path = str(Path(onnx_path).resolve())
        self.stochastic_latent = bool(stochastic_latent)
        self._tensor_names = {}
        for tensor in graph.initializer:
            self._add_tensor(tensor.name, numpy_helper.to_array(tensor))
        self._nodes = []
        known = set(self._tensor_names) | {"obs", "obs_history"}
        for node in graph.node:
            if node.domain not in ("", "ai.onnx") or node.op_type not in self._SUPPORTED:
                raise ValueError(f"Unsupported D1 policy ONNX operation {node.domain}:{node.op_type}")
            attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
            if set(attrs) - self._ATTRIBUTES[node.op_type]:
                raise ValueError(f"Unsupported attributes on ONNX operation {node.op_type}")
            if len(node.output) != 1 or any(name not in known for name in node.input):
                raise ValueError("Expected a topologically ordered single-output ONNX graph")
            if node.op_type == "RandomNormalLike" and attrs.get("dtype", 1) != 1:
                raise ValueError("Only float32 RandomNormalLike is supported")
            if node.op_type == "Constant":
                if "value" not in attrs:
                    raise ValueError("Only tensor-valued ONNX Constant is supported")
                self._add_tensor(node.output[0], numpy_helper.to_array(attrs["value"]))
            else:
                self._nodes.append((node.op_type, tuple(node.input), node.output[0], attrs))
            known.add(node.output[0])
        if "actions" not in known:
            raise ValueError("ONNX graph does not produce actions")
        self.to(device=device)
        self.eval()

    def _add_tensor(self, name, array):
        # numpy_helper may expose a read-only protobuf view. Copy once at load.
        tensor = torch.from_numpy(array.copy())
        if tensor.dtype != torch.float32:
            raise ValueError(f"Expected float32 ONNX tensor {name}, got {tensor.dtype}")
        buffer_name = f"onnx_tensor_{len(self._tensor_names)}"
        self.register_buffer(buffer_name, tensor)
        self._tensor_names[name] = buffer_name

    @torch.no_grad()
    def forward(self, obs, obs_history):
        if obs.ndim != 2 or obs.shape[1] != 57:
            raise ValueError("obs must have shape (N,57)")
        _batch_tensor(obs_history, 285, obs, "obs_history")
        first_buffer = getattr(self, next(iter(self._tensor_names.values())))
        if obs.device != first_buffer.device or obs.dtype != torch.float32:
            raise ValueError("D1 inputs must be float32 and on the policy device")
        values = {name: getattr(self, buffer) for name, buffer in self._tensor_names.items()}
        values.update(obs=obs, obs_history=obs_history)
        for op, names, output, attrs in self._nodes:
            args = [values[name] for name in names]
            if op == "Gemm":
                if (len(args) == 3 and not attrs.get("transA", 0) and attrs.get("transB", 0)
                        and attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0):
                    result = F.linear(args[0], args[1], args[2])
                else:
                    left = args[0].transpose(-1, -2) if attrs.get("transA", 0) else args[0]
                    right = args[1].transpose(-1, -2) if attrs.get("transB", 0) else args[1]
                    result = attrs.get("alpha", 1.0) * (left @ right)
                    if len(args) == 3:
                        result = result + attrs.get("beta", 1.0) * args[2]
            elif op == "Elu":
                result = F.elu(args[0], alpha=attrs.get("alpha", 1.0))
            elif op == "Mul":
                result = args[0] * args[1]
            elif op == "Add":
                result = args[0] + args[1]
            elif op == "Exp":
                result = args[0].exp()
            elif op == "RandomNormalLike":
                result = (torch.randn_like(args[0]) * attrs.get("scale", 1.0)
                          + attrs.get("mean", 0.0) if self.stochastic_latent else torch.zeros_like(args[0]))
            elif op == "Concat":
                result = torch.cat(args, dim=attrs["axis"])
            values[output] = result
        return values["actions"]
