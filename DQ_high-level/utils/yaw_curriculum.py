"""Online Level02 long-box reset curriculum. No action, observation or reward changes."""
from collections import Counter, deque
import random

import torch

from utils.yaw_metrics import LONG_BOXES, world_yaw

RANDOM, ORIGINAL, NEIGHBOR, MIDPOINT = range(4)


class _Lesson:
    """One failed scene in its original simulator slot. Angles are world-Z offsets."""

    def __init__(self, settings, first_sign):
        self.adaptive = settings['mode'] == 'adaptive'
        self.remaining = settings['maxEpisodes']
        self.first = first_sign * settings['offsetDeg']
        self.role, self.delta = ORIGINAL, 0.
        self.original = deque([False], maxlen=3)  # include the initial random failure
        self.middle = deque(maxlen=3)
        self.probes = deque()
        self.retest = deque()
        self.confirming = False
        self.easy = None
        self.hard = 0.

    def observe(self, won, counts):
        """Process exactly one completed practice trial. Return True when retired."""
        self.remaining -= 1
        if self.role == ORIGINAL:
            if self.easy is not None:
                counts['post-midpoint original episodes'] += 1
                counts['post-midpoint original successes'] += int(won)
            self.original.append(won)
            if sum(self.original) >= 2:
                counts['original mastered'] += 1
                return True
            if self.easy is not None:
                self.role, self.delta = MIDPOINT, (self.easy + self.hard) / 2
            elif self.adaptive and not any(self.original):
                # Check both sides. If either worked, require an independent
                # success on that same side before using it as a starting point.
                self.probes.extend((self.first, -self.first))
                self.role, self.delta = NEIGHBOR, self.probes.popleft()
                counts['probe starts'] += 1
        elif self.role == NEIGHBOR:
            if self.probes:
                if won:
                    self.retest.append(self.delta)
                self.delta = self.probes.popleft()
            elif not self.confirming:
                if won:
                    self.retest.append(self.delta)
                if not self.retest:
                    counts['no repeatable neighbor'] += 1
                    return True
                self.delta = self.retest.popleft()
                self.confirming = True
            elif won:
                self.easy = self.delta
                self.role, self.delta = MIDPOINT, self.easy / 2
                counts['repeatable neighbor'] += 1
            elif self.retest:
                self.delta = self.retest.popleft()
            else:
                counts['no repeatable neighbor'] += 1
                return True
        else:
            self.middle.append(won)
            if len(self.middle) == 3:
                if sum(self.middle) >= 2:
                    self.easy = self.delta
                    counts['midpoint advances'] += 1
                    self.middle.clear()
                elif not any(self.middle):
                    self.hard = self.delta
                    counts['midpoint retreats'] += 1
                    self.middle.clear()
            # Always re-test the actual failed angle, even after retreating.
            self.role, self.delta = ORIGINAL, 0.
        if not self.remaining:
            counts['budget exhausted'] += 1
            return True
        return False


class YawCurriculum:
    """Budget by completed episodes per object, independent of belt direction.

    A paused lesson can resume on its own slot after intervening random
    episodes. Its saved scene never follows the object down the belt. Normal
    resets still consume their usual random draws. No curriculum RNG is shared
    with the policy or simulator.
    """

    def __init__(self, n, names, settings, device, seed=44):
        self.settings = settings
        self.names = tuple(names)
        self.boxes = tuple(i for i, name in enumerate(names) if name in LONG_BOXES)
        self.rng = random.Random(seed)
        self.credit = Counter()
        self.starts = Counter()
        self.lessons = {}
        self.counts = Counter()
        self.role = torch.zeros(n, dtype=torch.long, device=device)
        self.offset = torch.zeros(n, device=device)
        self.plan = torch.zeros(n, 2, device=device)
        # robot pose, object pose, conveyor root height, surface height, belt speed
        self.fresh = torch.zeros(n, 17, device=device)
        self.origin = torch.zeros_like(self.fresh)

    def begin_reset(self, ids):
        self.role[ids] = self.plan[ids, 0].long()
        self.offset[ids] = self.plan[ids, 1]
        self.plan[ids] = 0

    @torch.no_grad()
    def apply(self, env, ids):
        """Called after ordinary actor randomization, before _start_conveyor."""
        robot, obj, table = env._robot_root_states, env._cube_root_states, env._table_root_states
        speed = env.vel_line_forward_y_level02
        self.fresh[ids] = torch.cat((robot[ids, :7], obj[ids, :7], table[ids, 2:3],
                                     env.table_heights[ids, None], speed[ids, None]), dim=1)
        selected = ids[self.role[ids] != RANDOM]
        if not len(selected):
            return
        scene = self.origin[selected]
        robot[selected, :7] = scene[:, :7]
        obj[selected, :3] = scene[:, 7:10]
        obj[selected, 3:7] = world_yaw(scene[:, 10:14], self.offset[selected])
        table[selected, 2] = scene[:, 14]
        env.table_commands[selected, 4] = scene[:, 14]
        env.table_heights[selected] = scene[:, 15]
        speed[selected] = scene[:, 16]

    @torch.no_grad()
    def finish(self, ids, success, valid):
        """Called once per true termination. Pick the next reset, never alter this outcome."""
        # Only compact terminal records cross to the host. Scenes stay on the GPU.
        rows = torch.stack((ids, success[ids].long(), self.role[ids], valid.long()), 1)
        waiting = {box: [] for box in self.boxes}
        failed = {box: [] for box in self.boxes}
        for i, won, role, ok in rows.cpu().tolist():
            box = i % len(self.names)
            if box not in self.boxes:
                continue
            if not ok:
                if role != RANDOM:
                    self.lessons.pop(i, None)
                self.counts['invalid episodes'] += 1
                continue
            self.credit[box] += self.settings['fraction']
            self.counts['eligible episodes'] += 1
            if role != RANDOM:
                self.counts['practice episodes'] += 1
                if self.lessons[i].observe(bool(won), self.counts):
                    del self.lessons[i]
                    continue
            if i in self.lessons:
                waiting[box].append(i)
            elif not won:
                failed[box].append(i)

        scheduled, start = [], []
        for box in self.boxes:
            # Complete active lessons first. Never spend more than this
            # object's share, even when many slots terminate simultaneously.
            # Terminal IDs arrive sorted. Shuffle ties with an independent
            # generator to avoid systematically privileging low-numbered slots.
            self.rng.shuffle(waiting[box])
            self.rng.shuffle(failed[box])
            slots = waiting[box] + failed[box]
            for i in slots[:int(self.credit[box] + 1.e-9)]:
                self.credit[box] -= 1.
                if i not in self.lessons:
                    sign = 1 if self.starts[box] % 2 == 0 else -1
                    self.lessons[i] = _Lesson(self.settings, sign)
                    self.starts[box] += 1
                    self.counts['lessons started'] += 1
                    start.append(i)
                lesson = self.lessons[i]
                scheduled.append((i, lesson.role, lesson.delta))
            # No backlog of unused practice episodes after long easy streaks.
            self.credit[box] = min(self.credit[box], 1.)
        if start:
            new = ids.new_tensor(start)
            self.origin[new] = self.fresh[new]
        if scheduled:
            plan = self.plan.new_tensor(scheduled)
            self.plan[plan[:, 0].long()] = plan[:, 1:]

    def metrics(self):
        tags = ('eligible episodes', 'practice episodes', 'invalid episodes', 'lessons started',
                'probe starts', 'repeatable neighbor', 'no repeatable neighbor',
                'midpoint advances', 'midpoint retreats', 'original mastered', 'budget exhausted',
                'post-midpoint original episodes', 'post-midpoint original successes')
        results = {'Yaw/course/' + tag: self.counts[tag] for tag in tags}
        results['Yaw/course/active lessons'] = len(self.lessons)
        if self.counts['eligible episodes']:
            results['Yaw/course/practice fraction'] = (
                self.counts['practice episodes'] / self.counts['eligible episodes'])
        if self.counts['post-midpoint original episodes']:
            results['Yaw/course/post-midpoint original success rate'] = (
                self.counts['post-midpoint original successes'] / self.counts['post-midpoint original episodes'])
        self.counts.clear()
        return results
