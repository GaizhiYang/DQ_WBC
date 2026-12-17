# D1/Piper asset for Isaac Gym

`d1_piper_l.xml` is the runtime MJCF asset, generated from `d1_piper_l.urdf`. Gym Preview ignores URDF mimic joints; MJCF provides the native PhysX fixed tendon needed to couple the two fingers. `d1_piper_l.source.urdf` is the untouched original description retained for provenance; its DAE visual references are not runtime dependencies. Original geometry remains in the source resource tree named in `ASSET_MANIFEST.json`.

The robot has 24 physical DOFs: 16 leg/wheel, 6 arm and 2 finger coordinates. The virtual `gripper` helper is fixed. For finger positions `q1,q2`, measured aperture is `w=q1-q2`; the passive tendon enforces `q1+q2=0` with finite compliance inside the PhysX solver. Only one motor effort is calculated: `F=clip(kp*(w_target-w)-kd*dw, -effortLimit, effortLimit)`. Virtual work maps it to `(F,-F)`. These are two generalized-force components of one motor, not independent finger PD controllers. Contact reactions are handled by the tendon and contact solver; finger positions are never projected or teleported during control.

The teacher still supplies one scalar action in column 6: -1 closed, 0 half-open, +1 open. Maximum nominal aperture is 0.1 m. Its previous virtual-joint observation slot now contains the measured aperture, followed by both measured finger coordinates. The frozen locomotion ONNX interface is unchanged.

The current teacher YAML sets `baseCommandVelocityLimit: 1.0`: normalized forward actions map to [-1, 1] m/s. Configurations without this field retain the previous 0.45 m/s (or 0.4 without command curriculum) limit.

`armOrientationRepresentation: rotation6d` encodes the measured and commanded TCP rotations as the first two rotation-matrix columns, removing the Euler singularity near the Piper forward pose. The three rotation actions are bounded axis-angle increments in the arm-base frame, left-composed onto a normalized quaternion goal. Object, EKF forecast and grasp-candidate feature layouts remain unchanged. This adds six observations per frame (default 1295 -> 1301; four frames 5180 -> 5204), so train a new teacher; old teacher weights cannot resume with the new observation interface. Saved configurations without this field retain the legacy RPY interface for playback, but playback still uses the current controller implementation.

The Piper IK solver enumerates shoulder/elbow/wrist branches, filters joint limits and selects a nearby feasible solution. Unreachable targets use bounded damped refinement. It solves once per teacher action, keeps body-relative goals and the 1 rad/s joint-target slew, and does not teleport joints. This is joint-limited kinematics, not collision-aware path planning.

`env.gripperControl` in `data/cfg/DQ_teacher_d1_piper.yaml` is the active configuration. Defaults are aperture KP=50 N/m, KD=1.5 N*s/m, effort limit=40 N; passive tendon spring/limit stiffness=100000 N/m and damping=100 N*s/m. The motor gains are equivalent to symmetric per-finger KP=100, KD=3 along the constrained motion. They are simulation aperture gains, not hardware motor-shaft gains or a calibrated motor torque limit.

The converter preserves source geometry, fixed links, joint frames/limits, masses and COMs. Gym's MJCF importer ignores inertial-frame orientation, so `D1PiperPickMulti` restores the full URDF inertia tensors before simulation with `recomputeInertia=False` and verifies the first actor's readback. Conversion validation compared all 37 bodies and 31 collision shapes. Source SHA256 and converter version are embedded in the generated XML; stale assets fail at startup. Regenerate from `DQ_high-level` with:

```bash
python -m utils.d1_piper_asset data/asset/d1_piper_l/d1_piper_l.urdf data/asset/d1_piper_l/d1_piper_l.xml
```

The tabletop teacher uses `fixed_piper_l.xml`. The converter starts at
`piper_base_link`, with six arm joints, two finger joints and the same tendon.
`FixedPiperPickMulti` fixes that root at the workbench height when importing
the asset. To regenerate it from `DQ_high-level`, run

```bash
python -m utils.d1_piper_asset data/asset/d1_piper_l/d1_piper_l.urdf data/asset/d1_piper_l/fixed_piper_l.xml --fixed-piper
```

Run `python tests/validate_d1_piper_gripper.py` with the dqwbc environment for empty motion, motor-disabled asymmetric loading, unilateral obstruction, sugar-box holding at 1g/2g, and release checks. Measured full-protocol coupling error was below 0.043 mm; this is a compliant solver constraint rather than an exact algebraic equality. These controller checks do not establish trained grasp success.

For a tabletop grasp with the entire robot, run `python tests/validate_d1_static_grasp.py --device cuda:0 --graphics-device 0 --num-envs 4`. It uses the production ONNX standing controller and scripted approach/close/lift/hold commands on a freely simulated 100 g sugar box. Fixtures span arm-base distances 0.35–0.50 m. No object attachment, lifting force or joint-state injection is used after initialization. The report distinguishes a 20 cm lift held for four seconds from the subsequent release/drop; this checks mechanical execution, not learned-teacher success. Add `--video --video-fps 10 --num-envs 1` for a lighter offscreen recording.

Piper visuals use the existing STL meshes, which contain the link-local geometry with the original Collada scene transforms already baked in. All 11 baked DAE/STL bounding boxes were compared before replacing the references; their maximum coordinate difference was below 1.1e-7 m. This avoids incomplete or detached Collada visuals in Isaac Gym. Outer shells are white and joints/fingers are black. Per-part material detail is lost, and the link2/link3 STLs omit some internal or decorative triangles. The unused copied DAE files were removed; their original hashes remain in the manifest.

This visual repair changes only Piper visual mesh references and materials. Collision shapes, inertial data, joint frames, limits and control parameters remain as before the repair. The manifest documents the separate helper-frame, mimic and fixed-joint adaptations made for the Gym importer.

The D1 environment imports cylinders with 32 sides (64 vertices per convex hull, 32 per cap). The original Isaac Sim 5 runtime uses analytic cylinders; finer Gym tessellation reduces wheel contact discretization within the [PhysX GPU convex contact limits](https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/docs/GPURigidBodies.html). The teacher configuration uses two internal physics substeps without changing the 200 Hz motor controller or 50 Hz policy.

Joint friction requires a separate compatibility decision: Sim 5's 0.589 Nm leg static breakaway effort is not Gym's dimensionless, load-scaled friction coefficient. `D1PiperSpec` records the original efforts separately and the Gym adapter sets its legacy coefficients to zero for all 24 physical joints. The source runtime has zero dynamic and viscous joint friction. Gym lacks an equivalent constant static-effort field, so this port omits the small breakaway term; it does not claim identical physics between engines. Wheel/ground surface friction is unchanged.
