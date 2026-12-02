"""One aperture actuator and a passive, solver-integrated Piper transmission.

w = q_left - q_right, c = q_left + q_right. The motor acts only on w;
the PhysX fixed tendon constrains c to zero. Its reaction is not motor effort.
Gains use N/m and N*s/m in aperture coordinates, not motor-shaft radians.
"""
import math

import torch


TENDON_NAME = 'piper_finger_coupling'


def gripper_motor_effort(q, dq, target_width, kp, kd, effort_limit):
    """Return two joint forces from ONE bounded aperture-coordinate effort.

    Virtual work: F*dw = F*dq_left - F*dq_right, so the mapping is (F, -F),
    with no factor of 1/2. No independent finger target PD is applied.
    ``target_width`` has the same batch shape as ``q[..., 0]``.
    """
    width = q[..., 0] - q[..., 1]
    speed = dq[..., 0] - dq[..., 1]
    effort = (kp * (target_width - width) - kd * speed).clamp(-effort_limit, effort_limit)
    return torch.stack((effort, -effort), dim=-1)


def gripper_control_settings(settings, spec):
    """Resolve one motor and one passive transmission, failing on bad units/values."""
    defaults = dict(kp=spec.gripper_kp, kd=spec.gripper_kd,
                    effortLimit=spec.gripper_effort,
                    couplingStiffness=spec.tendon_stiffness,
                    couplingDamping=spec.tendon_damping)
    unknown = set(settings) - set(defaults)
    if unknown:
        raise ValueError('Unknown gripperControl settings: ' + ', '.join(sorted(unknown)))
    defaults.update(settings)
    for name, value in defaults.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('gripperControl.%s must be finite and positive' % name)
    return defaults


def configure_gripper_tendon(gym, asset, stiffness, damping):
    """Require the actual imported constraint; URDF tags alone are insufficient.

    PhysX integrates this stiff passive constraint inside its contact solver,
    rather than applying a stiff explicit coupling force at the policy rate.
    """
    count = gym.get_asset_tendon_count(asset)
    if count != 1 or gym.get_asset_tendon_name(asset, 0) != TENDON_NAME:
        raise ValueError('D1/Piper requires its MJCF asset with one native finger tendon; '
                         'the Gym URDF importer does not implement mimic coupling')
    properties = gym.get_asset_tendon_properties(asset)
    props = properties[0]
    if props.num_joints != 2:
        raise ValueError('Piper coupling must contain exactly the two physical fingers')
    coefficients = dict(zip(
        [gym.get_asset_fixed_tendon_joint_name(asset, 0, index) for index in range(2)],
        gym.get_asset_fixed_tendon_joint_coefficients(asset, 0)))
    if coefficients != {'gripper_joint1': 1., 'gripper_joint2': 1.}:
        raise ValueError('Piper coupling must enforce q_left + q_right = 0; got %r' % coefficients)
    props.stiffness = stiffness
    props.damping = damping
    props.limit_stiffness = stiffness
    props.fixed_lower_limit = 0.
    props.fixed_upper_limit = 0.
    props.fixed_spring_rest_length = 0.
    props.is_fixed_limited = True
    if not gym.set_asset_tendon_properties(asset, properties):
        raise RuntimeError('Could not configure the native Piper finger constraint')
    return dict(name=TENDON_NAME, count=count, coefficients=coefficients,
                stiffness=stiffness, damping=damping)
