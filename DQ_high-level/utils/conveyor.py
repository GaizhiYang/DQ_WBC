"""Physical layout and contact filtering for the D1 Level02 conveyor."""

# Gym excludes shape pairs sharing any filter bit. The grasp object uses 0.
ROBOT_SELF = 1
CHASSIS_BELT = 2
TABLE_FILTER = 4
BELT_FILTER = CHASSIS_BELT | TABLE_FILTER


def conveyor_objects(objects):
    """Use a stable drill pose without altering shared assets or other motion levels."""
    if "power_drill" not in objects:
        return objects
    # Local X rotation of -90 degrees puts the mesh's +Y face on the belt.
    # max(y) of power_drill/collision.obj is 0.027043 m. All 30 local grasp
    # centers then sit above the belt, including after the random world yaw.
    objects = objects.copy()
    half = 0.5 ** 0.5
    objects["power_drill"] = dict(objects["power_drill"], height=0.027043,
                                  orientation=[-half, 0., 0., half])
    return objects


def conveyor_table_boxes(cfg):
    """(XY offset, XYZ size) pairs along X only. Both Y ends stay open."""
    width = cfg["tableSideWidth"]
    x = cfg["width"] / 2 + cfg["tableGap"] + width / 2
    size = (width, cfg["length"], cfg["maxHeight"])
    return (((-x, 0.), size), ((x, 0.), size))


def set_conveyor_robot_filters(names, ranges, shapes):
    """The wheeled base only hits the fixed table. Piper can touch either surface."""
    for name, span in zip(names, ranges):
        chassis = name in ("base_link", "imu_link") or name.startswith(
            ("F_", "R_", "FL_", "FR_", "RL_", "RR_"))
        mask = ROBOT_SELF | CHASSIS_BELT if chassis else ROBOT_SELF
        for index in range(span.start, span.start + span.count):
            shapes[index].filter = mask
