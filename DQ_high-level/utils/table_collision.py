"""GPU-compatible collision checks for the actual table and chassis boxes.

Isaac Gym's net-contact tensor has no other-body IDs. Use the URDF collision
box (not its visual mesh or base-object distance) to identify this body pair.
All fifteen separating axes are tested, including arbitrary roll/pitch/yaw.
"""

import math
import xml.etree.ElementTree as ET

import torch


def read_chassis_box(urdf_path, link_name="trunk"):
    """Read the single box collider and its link-local pose from the URDF."""
    link = ET.parse(urdf_path).getroot().find("link[@name='%s']" % link_name)
    collisions = [] if link is None else link.findall("collision")
    if len(collisions) != 1 or collisions[0].find("geometry/box") is None:
        raise ValueError("table/chassis reset requires one box collision on URDF link "
                         + link_name)
    return _read_collision_box(collisions[0])


def read_chassis_boxes(urdf_path, link_names):
    """Read every box on the requested chassis links, in link/local coordinates.

    Return (link_name, half_extents, xyz, xyzw) for each collider. Missing links,
    empty collision lists and non-box colliders fail instead of silently leaving
    a chassis part outside the table-contact termination rule.
    """
    root = ET.parse(urdf_path).getroot()
    boxes = []
    for name in link_names:
        link = root.find("link[@name='%s']" % name)
        collisions = [] if link is None else link.findall("collision")
        if not collisions or any(c.find("geometry/box") is None for c in collisions):
            raise ValueError("table/chassis reset requires box collisions on URDF link " + name)
        for collision in collisions:
            half, xyz, xyzw = _read_collision_box(collision)
            boxes.append((name, half, xyz, xyzw))
    return boxes


def _read_collision_box(collision):
    size = [float(v) for v in collision.find("geometry/box").get("size").split()]
    origin = collision.find("origin")
    xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None
                              else "0 0 0").split()]
    rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None
                              else "0 0 0").split()]
    if (len(size) != 3 or len(xyz) != 3 or len(rpy) != 3 or min(size) <= 0
            or not all(math.isfinite(v) for v in size + xyz + rpy)):
        raise ValueError("invalid chassis box geometry")
    sr, sp, sy = (math.sin(a / 2) for a in rpy)
    cr, cp, cy = (math.cos(a / 2) for a in rpy)
    xyzw = [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]
    return [v / 2 for v in size], xyz, xyzw


@torch.jit.script
def quaternion_box_axes(q: torch.Tensor) -> torch.Tensor:
    """Return world-space box axes as matrix rows; quaternions use xyzw."""
    q = q / q.norm(p=2, dim=-1, keepdim=True).clamp_min(1.e-12)
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
        2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
        2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y),
    ), -1).reshape(-1, 3, 3)


@torch.jit.script
def _separating_axes(axes_a: torch.Tensor, axes_b: torch.Tensor):
    cross_axes = torch.cross(axes_a[:, :, None, :].expand(-1, 3, 3, -1),
                             axes_b[:, None, :, :].expand(-1, 3, 3, -1),
                             dim=-1).reshape(-1, 9, 3)
    cross_norm = cross_axes.norm(p=2, dim=-1, keepdim=True)
    cross_axes = cross_axes / cross_norm.clamp_min(1.e-6)
    return torch.cat((axes_a, axes_b, cross_axes), dim=1), cross_norm > 1.e-6


@torch.jit.script
def box_separation(
    center_a: torch.Tensor, quat_a: torch.Tensor, half_a: torch.Tensor,
    center_b: torch.Tensor, quat_b: torch.Tensor, half_b: torch.Tensor,
) -> torch.Tensor:
    """Maximum signed separating-axis gap in metres (<= 0 means overlap).

    Positive values are an SAT gap, not a Euclidean closest-point distance.
    Parallel cross-product axes are discarded to avoid degenerate constraints.
    """
    axes_a, axes_b = quaternion_box_axes(quat_a), quaternion_box_axes(quat_b)
    axes, valid_cross = _separating_axes(axes_a, axes_b)
    distance = torch.bmm(axes, (center_b - center_a).unsqueeze(-1)).squeeze(-1).abs()
    radius_a = (torch.bmm(axes, axes_a.transpose(1, 2)).abs() * half_a).sum(-1)
    radius_b = (torch.bmm(axes, axes_b.transpose(1, 2)).abs() * half_b).sum(-1)
    gaps = distance - radius_a - radius_b
    gaps[:, 6:] = torch.where(valid_cross.squeeze(-1), gaps[:, 6:],
                             torch.full_like(gaps[:, 6:], -float("inf")))
    return gaps.max(dim=-1).values


@torch.jit.script
def _touching(
    gap: torch.Tensor, chassis_contact_force: torch.Tensor, pair_rest_offset: float,
) -> torch.Tensor:
    """Overlap is sufficient, even with cancelling forces; near contact needs force.

    PhysX can hold surfaces apart by their rest offsets. A 2 mm solver tolerance
    covers this case only when the chassis itself has contact force (> 0.01 N).
    Object, feet, arm and gripper contact forces never enter the predicate.
    """
    touching = gap <= 1.e-5  # floating-point tolerance, 0.01 mm
    solver_contact = ((gap <= max(0., pair_rest_offset) + .002)
                      & (chassis_contact_force.norm(p=2, dim=-1) > .01))
    return touching | solver_contact


@torch.jit.script
def table_chassis_contact(
    chassis_center: torch.Tensor, chassis_quat: torch.Tensor, chassis_half: torch.Tensor,
    table_center: torch.Tensor, table_quat: torch.Tensor, table_half: torch.Tensor,
    chassis_contact_force: torch.Tensor, pair_rest_offset: float,
) -> torch.Tensor:
    gap = box_separation(chassis_center, chassis_quat, chassis_half,
                         table_center, table_quat, table_half)
    return _touching(gap, chassis_contact_force, pair_rest_offset)


@torch.jit.script
def conveyor_chassis_contact(
    centers: torch.Tensor, orientations: torch.Tensor, half_extents: torch.Tensor,
    wall_centers: torch.Tensor, wall_half_extents: torch.Tensor,
    forces: torch.Tensor, pair_rest_offset: float,
) -> torch.Tensor:
    """Per-environment contact between oriented chassis boxes and axis-aligned walls.

    Poses and forces use [environment, box, component]. Half extents are
    shared across environments. Compute each chassis box's 15 SAT axes once
    and project both side tables together, keeping the belt and its ends open.
    """
    n, boxes, walls = centers.size(0), centers.size(1), wall_centers.size(1)
    chassis_axes = quaternion_box_axes(orientations.reshape(-1, 4))
    world = torch.eye(3, dtype=centers.dtype, device=centers.device)
    axes, valid_cross = _separating_axes(chassis_axes, world.expand(n * boxes, -1, -1))
    project = torch.bmm(axes, chassis_axes.transpose(1, 2)).abs()
    radius = (project.view(n, boxes, 15, 3) * half_extents[:, None, :]).sum(-1)
    offsets = (wall_centers[:, None, :, :] - centers[:, :, None, :]).reshape(-1, walls, 3)
    gaps = torch.bmm(axes, offsets.transpose(1, 2)).abs()
    gaps -= radius.reshape(-1, 15, 1)
    gaps -= torch.matmul(axes.abs(), wall_half_extents.transpose(0, 1))
    gaps[:, 6:].masked_fill_(~valid_cross, -float("inf"))
    # All candidate walls share the force of the same chassis body. Reduce
    # over walls before testing force, then over the separate chassis boxes.
    nearest = gaps.amax(1).amin(1).view(n, boxes)
    return _touching(nearest, forces, pair_rest_offset).any(1)


@torch.jit.script
def _wheel_bounds(positions: torch.Tensor, orientations: torch.Tensor, cylinders: torch.Tensor):
    """World centers and projected half extents of the URDF wheel cylinders."""
    n, wheels = positions.size(0), positions.size(1)
    axes = quaternion_box_axes(orientations.reshape(-1, 4)).view(n, wheels, 3, 3)
    world = torch.matmul(cylinders[:, :6].reshape(wheels, 2, 3), axes)
    centers = positions + world[:, :, 0]
    axis = world[:, :, 1].abs()
    extent = cylinders[:, 6:7] * (1. - axis.square()).clamp_min(0.).sqrt() + cylinders[:, 7:8] * axis
    return centers, extent


@torch.jit.script
def conveyor_wheel_prediction(
    positions: torch.Tensor, orientations: torch.Tensor, cylinders: torch.Tensor,
    wall_centers: torch.Tensor, wall_half_extents: torch.Tensor,
    base_orientation: torch.Tensor, forward_command: torch.Tensor,
) -> torch.Tensor:
    """Unweighted cost per action, before physics. The fixed sides run along world Y."""
    centers, extent = _wheel_bounds(positions, orientations, cylinders)
    delta = wall_centers[:, None, :, :] - centers[:, :, None, :]
    gaps = delta.abs() - wall_half_extents - extent[:, :, None, :]
    # Only consider a wheel alongside the finite side panel and at its height.
    # Select one nearest face, so retreat cannot be charged against the far panel.
    adjacent = (gaps[..., 1] <= 0.) & (gaps[..., 2] <= 0.)
    gap_x = gaps[..., 0].masked_fill(~adjacent, float("inf")).flatten(1)
    clearance, nearest = gap_x.min(dim=1, keepdim=True)
    normal = delta[..., 0].flatten(1).gather(1, nearest).squeeze(1).sign()
    heading_x = quaternion_box_axes(base_orientation)[:, 0, 0]
    inward = forward_command * heading_x * normal
    # 0.60 s of straight travel, saturating at 0.12 m/s of excess speed.
    allowed = clearance.squeeze(1).clamp_min(0.) / 0.60
    return ((inward - allowed) / 0.12).clamp(0., 1.)


@torch.jit.script
def conveyor_wheel_contact(
    positions: torch.Tensor, orientations: torch.Tensor, cylinders: torch.Tensor,
    wall_centers: torch.Tensor, wall_half_extents: torch.Tensor,
    wheel_forces: torch.Tensor, wall_forces: torch.Tensor,
) -> torch.Tensor:
    """Infer wheel/side-table contact from geometry and opposing net reactions.

    Gym reports body resultants, including ground support and traction. Check
    each wheel against both fixed tables, along the nearest separating face.
    """
    n = positions.size(0)
    centers, extent = _wheel_bounds(positions, orientations, cylinders)
    # [environment, wheel, table, world axis]. A tangential miss at a
    # table end must not be counted just because the X coordinates line up.
    delta = centers[:, :, None, :] - wall_centers[:, None, :, :]
    gaps = delta.abs() - wall_half_extents - extent[:, :, None, :]
    gap, face = gaps.max(dim=-1, keepdim=True)
    sign = delta.gather(-1, face).sign()
    wheel = wheel_forces[:, :, None, :].expand_as(delta).gather(-1, face)
    wall = wall_forces[:, None, :, :].expand_as(delta).gather(-1, face)
    # 3 mm allows for the tessellated wheel and solver separation. Multiple
    # wheels can push on one table, so their individual forces need not match.
    pairs = (gap <= .003) & (wheel * sign > 1.) & (wall * sign < -1.)
    return pairs.reshape(n, -1).any(1)
