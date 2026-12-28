"""Level02 long-box diagnostics, independent of the policy and its rewards."""
import math

import torch

from utils.d1_piper_ik import quat_to_matrix


# Long edges of the minimum-area rectangles around the three collision meshes
# in their resting poses (world XY, radians). A half turn identifies the same
# edge. These are physical object directions, not the current Ray candidate.
_REST_AXES = {'sugar_box': 0., 'lipton_tea': math.pi, 'toothpaste_1': 3.1202622962310693}
LONG_BOXES = tuple(_REST_AXES)
_ROLES = ('random', 'original', 'neighbor', 'midpoint')
_REGIONS = ('toward', 'away', 'other')
_BELTS = ('-Y', '+Y')


def world_yaw(q, degrees):
    """Left multiply xyzw by a world-Z rotation, preserving the support face."""
    x, y, z, w = q.unbind(1)
    half = degrees.deg2rad() * .5
    c, s = half.cos(), half.sin()
    return torch.stack((c*x - s*y, s*x + c*y, c*z + s*w, c*w - s*z), 1)


class YawMetrics:
    """Accumulate completed episodes since the previous TensorBoard write.

    Reuse GraspPoseMetrics' first crossings, including a crossing on the
    pinch frame. Compute rotations only for the long-box slots. The initial
    angle defines the group even if the object subsequently moves or spins.
    """

    names = LONG_BOXES

    def __init__(self, pose_metrics):
        self.pose = pose_metrics
        init = pose_metrics.init_quat
        names = pose_metrics.names
        n = len(init)
        obj = torch.arange(n, device=init.device) % len(names)
        lookup = [LONG_BOXES.index(name) if name in LONG_BOXES else -1 for name in names]
        self.box = obj.new_tensor(lookup)[obj]
        self.slots = (self.box >= 0).nonzero().flatten()
        yaw = init.new_tensor([_REST_AXES.get(name, 0.) for name in names])[obj]
        self.rest_yaw = yaw
        self.start_yaw = torch.zeros_like(yaw)
        rest = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), 1)
        self.local = (quat_to_matrix(init).transpose(1, 2) @ rest.unsqueeze(-1))
        self.group = obj.new_zeros(n)
        self.clear = torch.zeros(n, device=init.device, dtype=torch.bool)
        self.errors = init.new_full((n, 5), float('nan'))
        # Index zero absorbs untracked objects without filtering IDs on the CPU.
        self.shape = (len(_ROLES), len(_REGIONS), len(LONG_BOXES), len(_BELTS))
        self.sums = init.new_zeros((1 + math.prod(self.shape), 15))

    @torch.no_grad()
    def set_eval_orientation(self, ids, obj, belt_speed, direction):
        """Two matched 45-degree test conditions. Alternate which end leads."""
        ids = ids[self.box[ids] >= 0]
        angle = 45. if direction == 'away' else 135.
        flip = (ids // len(self.pose.names)) % 2
        degrees = belt_speed[ids].sign() * angle + 180. * flip - self.rest_yaw[ids].rad2deg()
        obj[ids, 3:7] = world_yaw(self.pose.init_quat[ids], degrees)

    @torch.no_grad()
    def reset(self, ids, obj, belt_speed, roles=None):
        """Call after the reset simulation. All arguments except ids use global slots."""
        axis = (quat_to_matrix(obj[ids, 3:7]) @ self.local[ids]).squeeze(-1)
        speed = belt_speed[ids]
        yaw = torch.atan2(axis[:, 1] * speed.sign(), axis[:, 0]).rad2deg()
        yaw = (yaw + 90.).remainder(180.) - 90.
        self.start_yaw[ids] = yaw
        # With motion drawn upward, the leading end points toward the robot
        # for negative slopes. Include both ends of the 30–60 degree interval.
        slanted = (yaw.abs() - 45.).abs() <= 15.0001
        region = torch.where(slanted, (yaw > 0).long(), 2)
        role = 0 if roles is None else roles[ids]
        key = ((role * len(_REGIONS) + region) * len(LONG_BOXES) + self.box[ids])
        key = key * len(_BELTS) + (speed > 0).long()
        self.group[ids] = torch.where(self.box[ids] >= 0, key + 1, 0)
        self.errors[ids] = float('nan')
        self.clear[ids] = False

    @torch.no_grad()
    def observe(self, env):
        """Call immediately after pose_metrics.observe, before terminal resets."""
        self.clear.logical_or_(env._grip.valid)
        ids = self.slots
        obj, tcp, base, target = quat_to_matrix(torch.stack((
            env._cube_root_states[ids, 3:7], env.ee_orn[ids],
            env._robot_root_states[ids, 3:7], env.curr_ee_goal_orn_quat[ids]), 1)).unbind(1)
        axis = (obj @ self.local[ids]).squeeze(-1)
        jaw = tcp[:, :, 1]
        goal = (base @ target[:, :, 1:2]).squeeze(-1)
        # Unsigned jaw axis: finger exchange should not change any error.
        actual = (axis * jaw).sum(1).abs().clamp_max(1.).asin().rad2deg()
        wanted = (axis * goal).sum(1).abs().clamp_max(1.).asin().rad2deg()
        tracking = (jaw * goal).sum(1).abs().clamp_max(1.).acos().rad2deg()
        hit40 = self.pose.steps_from_40[ids].isfinite()
        hit20, hit10 = self.pose._entry_angles[ids, :2].isfinite().unbind(1)
        hits = torch.stack((hit40, hit20, hit10, hit20, hit20), 1)
        values = torch.stack((actual, actual, actual, wanted, tracking), 1)
        old = self.errors[ids]
        self.errors[ids] = torch.where(hits & old.isnan(), values, old)

    @torch.no_grad()
    def finish(self, ids, successes):
        """Only terminal episodes enter counters, including failures and timeouts."""
        errors = self.errors[ids]
        valid = errors.isfinite()
        events = torch.stack((torch.ones_like(self.clear[ids]), successes[ids],
                              self.pose.ever_pinched[ids], self.clear[ids],
                              self.pose.angles[ids, 1].isfinite()), 1)
        rows = torch.cat((events, valid, errors.masked_fill(~valid, 0.)), 1)
        self.sums.index_add_(0, self.group[ids], rows)

    def metrics(self):
        """One host transfer per log window. No synthetic zero for missing rates."""
        counts = self.sums[1:].cpu().view(*self.shape, -1)
        result = {}

        def report(prefix, row, detailed):
            n, wins, pinch, clear, near = row[:5]
            result[prefix + 'episodes'] = int(n)
            result[prefix + 'successes'] = int(wins)
            if n:
                result[prefix + 'success rate'] = wins / n
            if not detailed:
                return
            result[prefix + 'pinched episodes'] = int(pinch)
            result[prefix + 'clear episodes'] = int(clear)
            result[prefix + 'entries 5cm'] = int(near)
            if n:
                result[prefix + 'pinch rate'] = pinch / n
                result[prefix + 'clear rate'] = clear / n
            for i, radius in enumerate(('40cm', '20cm', '10cm')):
                result[prefix + 'entries ' + radius] = int(row[5 + i])
            labels = ('jaw error 40cm', 'jaw error 20cm', 'jaw error 10cm',
                      'target error 20cm', 'tracking error 20cm')
            for label, number, total in zip(labels, row[5:10], row[10:]):
                if number:
                    result[prefix + label + ' (deg)'] = total / number

        for role, block in zip(_ROLES, counts):
            root = 'Yaw/' + role + '/'
            report(root + 'all/', block.sum((0, 1, 2)).tolist(), True)
            for region, group in zip(_REGIONS, block):
                prefix = root + region + '/'
                report(prefix, group.sum((0, 1)).tolist(), True)
                for name, obj in zip(LONG_BOXES, group.tolist()):
                    for belt, row in zip(_BELTS, obj):
                        report(prefix + name + '/' + belt + '/', row, False)
        self.sums.zero_()
        return result
