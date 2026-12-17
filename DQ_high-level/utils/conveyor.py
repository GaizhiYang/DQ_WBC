"""Speed schedule and geometry for the fixed Piper conveyor."""
from .config import WORKBENCH_FRONT_X


def conveyor_speed_range(belt, step, total_steps, is_eval):
    """Sample new episodes at the current difficulty. Evaluation uses the full range."""
    low, high = belt["speedRange"]
    fraction = belt.get("speedRampFraction", 0.)
    if is_eval or not fraction or step >= total_steps * fraction:
        return low, high
    start = belt["initialMaxSpeed"]
    return low, start + (high - start) * step / (total_steps * fraction)


def workbench_urdf(belt, height, thickness, period, physics_dt):
    """Build a single fixed link relative to the foot of the arm mount.

    The moving contact box has one extra period of length and its centre
    travels by +/- half a period. Both ends therefore stay inside the fixed
    covers. Only the workbench itself adds a collision shape.
    """
    depth = .50
    bench = f"""
        <origin xyz="{WORKBENCH_FRONT_X - depth / 2} 0 {height / 2}"/>
        <geometry><box size="{depth} 1.2 {height}"/></geometry>"""
    # Allow one tick after crossing the wrap point and one for a partial reset.
    overlap = .002 + 2 * belt['speedRange'][1] * physics_dt
    end = (belt['length'] + period) / 2
    covers = ''.join(f"""
      <visual>
        <origin xyz="{belt['centerX']} {y} {height - thickness / 2}"/>
        <geometry><box size="{belt['width'] + .004} {period + 2 * overlap} {thickness + .004}"/></geometry>
        <material name="cover{index}"><color rgba="0.08 0.12 0.16 1"/></material>
      </visual>""" for index, y in enumerate((-end, end)))
    return f"""<robot name="workbench">
    <link name="workbench">
      <collision>{bench}</collision>
      <visual>{bench}
        <material name="top"><color rgba="0.85 0.85 0.85 1"/></material>
      </visual>{covers}
    </link>
</robot>"""
