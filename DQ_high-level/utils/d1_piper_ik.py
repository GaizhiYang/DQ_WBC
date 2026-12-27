"""Batched, branch-aware Piper IK in ``piper_base_link`` coordinates.

The installed arm has a planar shoulder/elbow and a spherical Z-Y-Z wrist.
Enumerate all eight shoulder/elbow/wrist branches before applying limits; never
clip the first local-IK branch and mistake it for the only reachable solution.
Analytic solutions use ideal right-angle URDF rotations (the source rounds them
by < 1e-7 rad). FK and the bounded fallback use the exact installed URDF.

This is a kinematic solver, not a collision/path planner. The environment retains
its joint-target velocity limit when moving toward the selected solution.
"""
import math
import xml.etree.ElementTree as ET

import torch

from .d1_piper_robot import ASSET_PATH, ARM_JOINT_NAMES, _chain, _rpy_matrix


def quat_to_matrix(quaternion):
    q = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def _rotz(angle):
    c, s = angle.cos(), angle.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*angle.shape, 3, 3)


def _wrap(angle):
    return torch.remainder(angle + math.pi, 2*math.pi) - math.pi


def matrix_to_quat(rotation):
    """Unit xyzw quaternion, using the largest component even at a half-turn."""
    # The largest quaternion component is numerically well conditioned at pi.
    m = rotation
    values = torch.stack((1+m[..., 0, 0]-m[..., 1, 1]-m[..., 2, 2],
                          1-m[..., 0, 0]+m[..., 1, 1]-m[..., 2, 2],
                          1-m[..., 0, 0]-m[..., 1, 1]+m[..., 2, 2],
                          1+m[..., 0, 0]+m[..., 1, 1]+m[..., 2, 2]), -1).clamp_min(0)
    candidates = torch.stack((
        torch.stack((values[..., 0], m[..., 0, 1]+m[..., 1, 0], m[..., 0, 2]+m[..., 2, 0], m[..., 2, 1]-m[..., 1, 2]), -1),
        torch.stack((m[..., 0, 1]+m[..., 1, 0], values[..., 1], m[..., 1, 2]+m[..., 2, 1], m[..., 0, 2]-m[..., 2, 0]), -1),
        torch.stack((m[..., 0, 2]+m[..., 2, 0], m[..., 1, 2]+m[..., 2, 1], values[..., 2], m[..., 1, 0]-m[..., 0, 1]), -1),
        torch.stack((m[..., 2, 1]-m[..., 1, 2], m[..., 0, 2]-m[..., 2, 0], m[..., 1, 0]-m[..., 0, 1], values[..., 3]), -1)), -2)
    index = values.argmax(-1)
    q = candidates.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(q[..., 3:] < 0, -q, q)


def rotation_vector(rotation):
    """Stable matrix logarithm, including rotations near pi (no Euler angles)."""
    q = matrix_to_quat(rotation)
    sine = q[..., :3].norm(dim=-1, keepdim=True)
    scale = 2*torch.atan2(sine, q[..., 3:].clamp_min(0))/sine.clamp_min(1e-12)
    return q[..., :3] * torch.where(sine > 1e-7, scale, torch.full_like(scale, 2.))


class PiperIK:
    """CPU/CUDA solver. Inputs have shape (batch, 3/4/6); quaternions are xyzw."""
    def __init__(self, device='cpu', dtype=torch.float32, urdf_path=ASSET_PATH,
                 damping=.02, fallback_iterations=8):
        self.device, self.dtype = device, dtype
        self.damping, self.fallback_iterations = float(damping), int(fallback_iterations)
        root = ET.parse(urdf_path).getroot()
        chain = _chain(root, 'piper_base_link', 'end_effector')
        self.origins, self.rotations, limits = [], [], []
        fixed_position = torch.zeros(3, device=device, dtype=dtype)
        fixed_rotation = torch.eye(3, device=device, dtype=dtype)
        seen = []
        for joint in chain:
            origin = joint.find('origin')
            xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()]
            rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()]
            p = torch.tensor(xyz, device=device, dtype=dtype)
            r = torch.tensor(_rpy_matrix(rpy), device=device, dtype=dtype)
            if joint.get('type') == 'revolute':
                if joint.find('axis').get('xyz') != '0 0 1':
                    raise ValueError('Piper analytic IK requires local Z revolute axes')
                seen.append(joint.get('name'))
                self.origins.append(p)
                self.rotations.append(r)
                limit = joint.find('limit')
                limits.append((float(limit.get('lower')), float(limit.get('upper'))))
            elif joint.get('type') == 'fixed' and len(seen) == 6:
                fixed_position += fixed_rotation @ p
                fixed_rotation = fixed_rotation @ r
            else:
                raise ValueError('Unsupported Piper kinematic chain')
        if tuple(seen) != ARM_JOINT_NAMES:
            raise ValueError('Piper IK requires joint1..joint6 in chain order')
        self.lower = torch.tensor([v[0] for v in limits], device=device, dtype=dtype)
        self.upper = torch.tensor([v[1] for v in limits], device=device, dtype=dtype)
        self.tip_position, self.tip_rotation = fixed_position, fixed_rotation
        # Validate the geometry used by the closed form; fail loudly if a new
        # robot asset is substituted instead of silently solving the wrong arm.
        expected_p = [[0, 0, .123], [0, 0, 0], [.33823, 0, 0], [-.02301, -.32075, 0], [0, 0, 0], [0, -.091, 0]]
        expected_rpy = [[0, 0, 0], [math.pi/2, -.1357866, -math.pi], [0, 0, -1.7938494], [math.pi/2, 0, 0], [-math.pi/2, 0, 0], [math.pi/2, 0, 0]]
        for p, r, ep, er in zip(self.origins, self.rotations, expected_p, expected_rpy):
            if not (torch.allclose(p, p.new_tensor(ep), atol=1e-6, rtol=0) and
                    torch.allclose(r, r.new_tensor(_rpy_matrix(er)), atol=1e-6, rtol=0)):
                raise ValueError('Piper analytic IK geometry differs from supported URDF')
        if not (torch.allclose(fixed_position, fixed_position.new_tensor([0, 0, .1]), atol=1e-6, rtol=0) and
                torch.allclose(fixed_rotation, torch.eye(3, device=device, dtype=dtype), atol=1e-6, rtol=0)):
            raise ValueError('Piper analytic IK TCP differs from supported URDF')
        self.ideal_r2 = torch.tensor(_rpy_matrix(expected_rpy[1]), device=device, dtype=dtype)
        self.ideal_r4 = torch.tensor(_rpy_matrix(expected_rpy[3]), device=device, dtype=dtype)
        self.eye = torch.eye(6, device=device, dtype=dtype)
        self.weight = torch.tensor([1., 1., 1., .15, .15, .15], device=device, dtype=dtype)
        self._trial_scales = self.weight.new_tensor([1., .5, .25])[None, :, None]
        self._wrist_sign = self.weight.new_tensor([1., -1.])

    def forward(self, joints, jacobian=False):
        shape = joints.shape[:-1]
        position = joints.new_zeros(*shape, 3)
        rotation = torch.eye(3, device=joints.device, dtype=joints.dtype).expand(*shape, 3, 3)
        pivots, axes = [], []
        for index in range(6):
            position = position + (rotation @ self.origins[index].unsqueeze(-1)).squeeze(-1)
            rotation = rotation @ self.rotations[index]
            if jacobian:
                pivots.append(position)
                axes.append(rotation[..., :, 2])
            rotation = rotation @ _rotz(joints[..., index])
        position = position + (rotation @ self.tip_position.unsqueeze(-1)).squeeze(-1)
        rotation = rotation @ self.tip_rotation
        if not jacobian:
            return position, rotation
        axes = torch.stack(axes, -2)
        linear = torch.cross(axes, position.unsqueeze(-2)-torch.stack(pivots, -2), dim=-1)
        return position, rotation, torch.cat((linear.transpose(-1, -2), axes.transpose(-1, -2)), -2)

    def branches(self, position, rotation, reference):
        wrist = position - .191*rotation[..., :, 2] - self.origins[0]
        yaw = torch.atan2(wrist[:, 1], wrist[:, 0])
        yaw = torch.where(wrist[:, :2].norm(dim=-1) < 1e-6, reference[:, 0], yaw)
        q1 = _wrap(torch.stack((yaw, yaw+math.pi), -1))
        r1 = _rotz(q1)
        planar = (self.ideal_r2.T @ r1.transpose(-1, -2) @ wrist[:, None, :, None]).squeeze(-1)
        l1, l2 = .33823, math.hypot(.02301, .32075)
        phi = math.atan2(-.32075, -.02301)-1.7938494
        cosine = (planar[..., :2].square().sum(-1)-l1*l1-l2*l2)/(2*l1*l2)
        elbow = torch.acos(cosine.clamp(-1., 1.))
        elbow = torch.stack((elbow, -elbow), -1)
        q2 = _wrap(torch.atan2(planar[..., 1], planar[..., 0])[..., None] -
                   torch.atan2(l2*elbow.sin(), l1+l2*elbow.cos()))
        q3 = _wrap(elbow-phi)
        q1 = q1[..., None].expand_as(q2)
        before_wrist = _rotz(q1) @ self.ideal_r2 @ _rotz(q2-1.7938494) @ _rotz(q3) @ self.ideal_r4
        residual = before_wrist.transpose(-1, -2) @ rotation[:, None, None]
        beta = torch.acos(residual[..., 2, 2].clamp(-1., 1.))
        sign = self._wrist_sign
        q5 = beta[..., None]*sign
        q4 = torch.atan2(residual[..., 1, 2, None]*sign, residual[..., 0, 2, None]*sign)
        q6 = torch.atan2(residual[..., 2, 1, None]*sign, -residual[..., 2, 0, None]*sign)
        # At a straight wrist, only q4+q6 is observable. Preserve the previous
        # distribution between those joints rather than allowing atan2(0,0)
        # noise to choose an arbitrary wrist flip.
        total = torch.atan2(residual[..., 1, 0], residual[..., 0, 0])
        previous_total = reference[:, 3]+reference[:, 5]
        total = previous_total[:, None, None] + _wrap(total-previous_total[:, None, None])
        lower4 = torch.maximum(self.lower[3], total-self.upper[5])
        upper4 = torch.minimum(self.upper[3], total-self.lower[5])
        straight4 = torch.maximum(torch.minimum(reference[:, 3, None, None], upper4), lower4)
        straight = (beta < 1e-5)[..., None]
        q4 = torch.where(straight, straight4[..., None], q4)
        q6 = torch.where(straight, (total-straight4)[..., None], q6)
        values = torch.stack((q1[..., None].expand_as(q4), q2[..., None].expand_as(q4),
                              q3[..., None].expand_as(q4), q4, q5, q6), -1).reshape(-1, 8, 6)
        reachable = (cosine.abs() <= 1.+1e-6)[..., None, None].expand(-1, -1, 2, 2).reshape(-1, 8)
        valid = reachable & (values >= self.lower-1e-6).all(-1) & (values <= self.upper+1e-6).all(-1)
        return values, valid

    def _error(self, joints, position, rotation, jacobian=False):
        state = self.forward(joints, jacobian)
        error = torch.cat((position-state[0], rotation_vector(rotation @ state[1].transpose(-1, -2))), -1)
        return (error*self.weight, state[2]*self.weight[:, None]) if jacobian else error*self.weight

    def _bounded_refine(self, joints, position, rotation, *, limits=None, iterations=None):
        # Projected LM with an active set: joints at a limit cannot keep asking
        # to move farther out; the remaining columns must do that work.
        low, high = (self.lower, self.upper) if limits is None else limits

        def increment(jac, error):
            jt = jac.transpose(-1, -2)
            system = jac @ jt + self.damping**2*self.eye
            # Avoid four CUDA error-check synchronizations per two-step projection.
            # The ordinary IK fallback retains its original checked solve.
            if limits is None:
                update = torch.linalg.solve(system, error[..., None])
            else:
                update, info = torch.linalg.solve_ex(system, error[..., None])
                update = update.masked_fill((info != 0)[:, None, None], 0.)
            return (jt @ update).squeeze(-1)

        q = joints.clone()
        for _ in range(self.fallback_iterations if iterations is None else iterations):
            error, jac = self._error(q, position, rotation, True)
            step = increment(jac, error)
            outward = ((q <= low+1e-5) & (step < 0)) | ((q >= high-1e-5) & (step > 0))
            jac = jac * (~outward).unsqueeze(-2)
            step = increment(jac, error).clamp(-.25, .25)
            candidates = q[:, None]+step[:, None]*self._trial_scales
            candidates = torch.maximum(torch.minimum(candidates, high.unsqueeze(-2)), low.unsqueeze(-2))
            candidate_error = self._error(candidates, position[:, None], rotation[:, None]).square().sum(-1)
            index = candidate_error.argmin(-1)
            best = candidates[torch.arange(len(q), device=q.device), index]
            improved = candidate_error.gather(-1, index[:, None]).squeeze(-1) < error.square().sum(-1)
            q = torch.where(improved[:, None], best, q)
        return q

    @torch.no_grad()
    def solve(self, position, quaternion, reference):
        rotation = quat_to_matrix(quaternion)
        reference = torch.maximum(torch.minimum(reference, self.upper), self.lower)
        candidates, valid = self.branches(position, rotation, reference)
        distance = (candidates-reference[:, None]).square().sum(-1)
        index = torch.where(valid, distance, torch.full_like(distance, float('inf'))).argmin(-1)
        rows = torch.arange(len(reference), device=reference.device)
        result = candidates[rows, index]
        exact = valid.any(-1)
        unresolved = (~exact).nonzero(as_tuple=False).flatten()
        if len(unresolved):
            bounded = torch.maximum(torch.minimum(candidates[unresolved], self.upper), self.lower)
            bounded = torch.cat((reference[unresolved, None], bounded), 1)
            errors = self._error(bounded, position[unresolved, None], rotation[unresolved, None]).square().sum(-1)
            # Pose accuracy takes precedence; only use continuity to break ties.
            score = errors + 1e-8*(bounded-reference[unresolved, None]).square().sum(-1)
            seed = bounded[torch.arange(len(unresolved), device=reference.device), score.argmin(-1)]
            result[unresolved] = self._bounded_refine(seed, position[unresolved], rotation[unresolved])
        result = torch.maximum(torch.minimum(result, self.upper), self.lower)
        return result

    @torch.no_grad()
    def step_anchor(self, previous):
        """Pose of the last rate-limited joint target in piper_base_link."""
        position, rotation = self.forward(previous)
        return position, matrix_to_quat(rotation)

    @torch.no_grad()
    def step_target(self, position, quaternion, previous, budget, mode):
        """Return the next joint target and the original IK solution before rate limiting.

        previous is a legal [N, 6] joint target. budget is the allowed joint
        displacement in radians per high-level step, scalar or [N].
        """
        raw_ik = self.solve(position, quaternion, previous)
        target = self.step_from_ik(position, quaternion, previous, budget, mode, raw_ik)
        return target, raw_ik

    @torch.no_grad()
    def step_from_ik(self, position, quaternion, previous, budget, mode, raw_ik):
        """Reuse a single IK result when scoring probes under several time budgets."""
        if mode not in ('rebase', 'bounded'):
            raise ValueError("Piper step mode must be 'rebase' or 'bounded'")
        if torch.is_tensor(budget):
            if budget.ndim > 1 or (budget.ndim and len(budget) != len(previous)):
                raise ValueError('Piper joint budget must be scalar or [N]')
            budget = budget.to(previous).reshape(-1, 1)
            torch._assert_async((torch.isfinite(budget) & (budget >= 0)).all(),
                                'Piper joint budget must be finite and nonnegative')
        elif not math.isfinite(budget) or budget < 0:
            raise ValueError('Piper joint budget must be finite and nonnegative')
        low = torch.maximum(previous - budget, self.lower)
        high = torch.minimum(previous + budget, self.upper)
        target = torch.clamp(raw_ik, min=low, max=high)
        if mode == 'bounded':
            # Keep the clipped result for sub-tolerance overshoots, but re-solve
            # larger ones starting at the last target, inside this step's box.
            ids = ((raw_ik-target).abs().amax(-1) > 1e-5).nonzero().flatten()
            if len(ids):
                target[ids] = self._bounded_refine(
                    previous[ids], position[ids], quat_to_matrix(quaternion[ids]),
                    limits=(low[ids], high[ids]), iterations=2)
        return target
