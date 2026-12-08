"""Pure-Python / PyTorch specification for F1 100 Hz Stage 1 v2 base retrain (no Isaac Gym).

Designed from real-robot 2026-12-08 forensics + Q3 X1 success route:
  1. NO hard clamping of policy q_des (stance q_des is a virtual torque command
     tau = Kp*(q_des - q); clamping q_des artificially caps push-off & anti-fall
     torque). Real hardware safety is enforced in motor space (dcu_x1.yaml guard).
  2. Dual measured-pose (dof_pos) ankle posture constraints (all gait modes):
     a) Measured ankle pitch soft lower bound (-0.38 rad, scale 0.05, weight -1.0)
        keeping effective ratio r_eq <= 2.22x and far from -0.552 rad dead-center.
     b) Measured (pitch, roll) parallel-map motor margin penalty (< 0.35 rad to
        nearest FK table edge via closed-form IK, scale 0.10, weight -1.0),
        giving >2x margin before the deployment 0.15 rad virtual spring wall.
  3. Shallower, level-foot swing reference delta (-0.20 / +0.28 / -0.08 rad; sum = 0.0)
     instead of the X1-inherited -0.25 / +0.35 / -0.16 rad.
  4. Restored per-joint identification DR + real F1 delay/rise (action [2,12] ms,
     feedback [0,10] ms, ankle delivery tau = 2 ms) in parameter_identification.json.
"""

TASK = 'f1_walk_stage1'
PROFILE = 'stage1_100hz_identified'
RECIPE = 'stage1_v2_100hz'
GOAL_REVISION = 'F1-WALK-100HZ-v3'
EXPERIMENT_NAME = 'f1_walk_stage1_v2_100hz'
ITERATIONS = 6000
SEGMENT_ITERATIONS = 1500

ANKLE_LIMIT_JOINT_LIMIT_RAD = 0.523599   # URDF limit used for map provenance/fallback

ANKLE_PITCH_SOFT_LOWER_RAD = -0.38       # roll=0 r_eq=2.22x; roll=±0.15 m_margin=+0.492 rad
ANKLE_PITCH_SOFT_LOWER_SCALE_RAD = 0.05  # 0.05 rad violation => unit term (equiv. -20/rad)
ANKLE_PITCH_SOFT_LOWER_WEIGHT = -1.0     # all-mode active (no pure_forward gate)
ANKLE_PITCH_JOINTS = ('left_ankle_pitch_joint', 'right_ankle_pitch_joint')

ANKLE_MOTOR_MARGIN_THRESHOLD_RAD = 0.35  # >2x before real-robot 0.15 rad virtual spring wall
ANKLE_MOTOR_MARGIN_SCALE_RAD = 0.10      # 0.10 rad shortfall => unit term (equiv. -10/rad)
ANKLE_MOTOR_MARGIN_WEIGHT = -1.0         # all-mode active on measured (dof_pos_pitch, dof_pos_roll)

# Exact left/right mirror swing delta; sagittal sum = -0.20 + 0.28 - 0.08 = 0.00 (level foot).
# Peak swing ankle_pitch ref = -0.20350064 - 0.08 = -0.2835 rad (0.0965 rad above -0.38 floor).
SWING_JOINT_DELTA = (
    -0.20, 0.05, -0.11, 0.28, -0.08, 0.0,
    -0.20, -0.05, 0.11, 0.28, -0.08, 0.0,
)

DELAY_SEGMENTS = (
    {'name': 's1', 'action_ms': (2, 4), 'feedback_ms': (0, 3)},
    {'name': 's2', 'action_ms': (2, 7), 'feedback_ms': (0, 5)},
    {'name': 's3', 'action_ms': (2, 10), 'feedback_ms': (0, 8)},
    {'name': 's4', 'action_ms': (2, 12), 'feedback_ms': (0, 10)},
)


def ankle_pitch_soft_lower_term(pitch, floor_rad=ANKLE_PITCH_SOFT_LOWER_RAD,
                                error_scale_rad=ANKLE_PITCH_SOFT_LOWER_SCALE_RAD):
    """All-mode linear excess below floor_rad, summed across both ankles (no dt)."""
    if error_scale_rad <= 0.0:
        raise ValueError('ankle_pitch_soft_lower_scale_rad must be positive')
    excess = (float(floor_rad) - pitch).clamp_min(0.0)
    return (excess / float(error_scale_rad)).sum(dim=1)


def ankle_motor_margin_term(margin_left, margin_right,
                            threshold_rad=ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
                            error_scale_rad=ANKLE_MOTOR_MARGIN_SCALE_RAD):
    """All-mode linear penalty when measured-pose motor margin falls below threshold_rad."""
    if error_scale_rad <= 0.0:
        raise ValueError('ankle_motor_margin_scale_rad must be positive')
    short_l = (float(threshold_rad) - margin_left).clamp_min(0.0)
    short_r = (float(threshold_rad) - margin_right).clamp_min(0.0)
    return ((short_l + short_r) / float(error_scale_rad)).to(dtype=margin_left.dtype)
