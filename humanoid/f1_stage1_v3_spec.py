"""Pure-Python specification for F1 100 Hz Stage 1 v3 robust-delay base (Route B, no torch/Isaac Gym).

Clean Stage 1 base warm-started from r11 model_6000.pt (never exposed to tight 12 ms + 2 ms
delay), restoring r14/r18 real-robot-validated [5,40]/[0,40] ms + 7 ms ankle delivery phase
margin while keeping every F1 Stage 1 v2 hardware & reward improvement:
  * 4-segment delay curriculum (4 x 750 = 3000 updates; cumulative 6000 + 3000 = 9000):
      s1: action [5, 15] ms, feedback [0, 10] ms  (750 updates)
      s2: action [5, 25] ms, feedback [0, 20] ms  (750 updates)
      s3: action [5, 35] ms, feedback [0, 30] ms  (750 updates)
      s4: action [5, 40] ms, feedback [0, 40] ms  (750 updates)
    with ankle torque delivery_tau_d = 0.007 s (7 ms) throughout.
  * Retains Q3 X1 Stage 1 anchors (heading_command=True, yaw_hold=False, lin_vel_x=[-0.4, 1.2],
    target_feet_height=[0.03, 0.06] m, cycle_time=0.7 s, curriculum=False), lateral_swing_direction=0.0,
    symmetric body-velocity progress bonus (fwd=1.0, lat=1.0, fwd+turn=0.5), dual measured-pose
    ankle constraints (pitch >= -0.38, motor_margin >= 0.35), unclamped q_des, level-foot swing ref,
    and new identification friction/damping/armature DR.
"""

from humanoid.f1_stage1_v2_spec import (
    ANKLE_LIMIT_JOINT_LIMIT_RAD,
    ANKLE_MOTOR_MARGIN_SCALE_RAD,
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_JOINTS,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    FORWARD_PROGRESS_BONUS_SCALE,
    FORWARD_TURN_PROGRESS_BONUS_SCALE,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PROFILE,
    SWING_JOINT_DELTA,
    TASK,
)

RECIPE = 'stage1_v3_100hz'
GOAL_REVISION = 'F1-WALK-100HZ-v5'
EXPERIMENT_NAME = 'f1_walk_stage1_v3_100hz'
PARENT_ITERATION = 6000

DELIVERY_TAU_S = 0.007
FINAL_ACTION_DELAY_MS = (5, 40)
FINAL_FEEDBACK_DELAY_MS = (0, 40)

DELAY_SEGMENTS = (
    {'name': 's1', 'action_ms': (5, 15), 'feedback_ms': (0, 10), 'iterations': 750},
    {'name': 's2', 'action_ms': (5, 25), 'feedback_ms': (0, 20), 'iterations': 750},
    {'name': 's3', 'action_ms': (5, 35), 'feedback_ms': (0, 30), 'iterations': 750},
    {'name': 's4', 'action_ms': (5, 40), 'feedback_ms': (0, 40), 'iterations': 750},
)
ITERATIONS = sum(seg['iterations'] for seg in DELAY_SEGMENTS)
