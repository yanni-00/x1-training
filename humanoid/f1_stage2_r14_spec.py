"""Pure-Python specification for F1 100 Hz r14/r18-based parallel tracks (no torch/Isaac Gym).

Replaces the failed r11-lineage warm starts (r11_6000 had 0-delay high-gain Jacobian
s_dq_lap=-0.797 / w_imp_w=2.500 FAIL and narrow std=0.068) with the two verified
r14/r18 parents that ALREADY pass the offline Jacobian stability gate and share
the exact [5,40]/[0,40] ms + 7 ms ankle LPF phase margin:
  * Track 1 (Main): stage2_r14_100hz
      Parent: r14_6000 (warm_start_stage2/model_6000.pt, Jacobian PASS, std=0.138)
      Budget: +2500 updates (cumulative 8500) directly at [5,40]/[0,40] ms + 7 ms LPF
      Physics: full exp_003 DR around r14 nominal center (nominal_identification=False)
      Stage 2: low-lift [0.02,0.04], lin_vel_x [0.1,0.4], heading=False, yaw_hold=True
               (+ raw_yaw_cmd stand/mode gating), short stand [2,3] s (prevents stand-still)
      Ankle: all-mode dual measured-pose penalties (-0.38/-1.0 & motor_margin 0.35/-1.0),
             level-foot SWING_JOINT_DELTA, unclamped q_des, lateral_swing_direction=0.0,
             symmetric velocity progress bonus (fwd=1.0, lat=0.6, fwd+turn=0.5).
  * Track 2 (Minimal-delta fallback / DR ablation): r18_ankle_safe_100hz
      Parent: r18_7500 (warm_start_r18/model_1500.pt, Jacobian PASS, std=0.147; proven
              smooth stand + startup on real F1, failed only on ankle -0.538 rad limit)
      Budget: +2000 updates (cumulative 9500) directly at [5,40]/[0,40] ms + 7 ms LPF
      Physics: nominal_identification=True (no heavy knee-viscous DR jump; isolates ankle fix)
      Stage 2: keeps r18 heading=False, yaw_hold=False, [0.02,0.04], [0.1,0.4], short stand [2,3]
      Ankle: same all-mode dual measured-pose penalties + level-foot swing ref + w=0 / lat=0.6.
"""

from humanoid.f1_stage2_v2_spec import (
    ANKLE_LIMIT_JOINT_LIMIT_RAD,
    ANKLE_MOTOR_MARGIN_SCALE_RAD,
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_JOINTS,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    CYCLE_TIME_S,
    FORWARD_PROGRESS_BONUS_SCALE,
    FORWARD_TURN_PROGRESS_BONUS_SCALE,
    FORWARD_VX_RANGE,
    GAIT_MODES,
    GAIT_TIME_RANGE,
    HEADING_COMMAND,
    JOINT_SYMMETRY_WEIGHT,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PROFILE,
    SWING_JOINT_DELTA,
    TARGET_FEET_HEIGHT,
    TARGET_FEET_HEIGHT_MAX,
    TASK,
    YAW_HOLD_CLIP,
    YAW_HOLD_GAIN,
    YAW_HOLD_TURN_THRESHOLD,
)

DELIVERY_TAU_S = 0.007
ACTION_DELAY_MS = (5, 40)
FEEDBACK_DELAY_MS = (0, 40)

# Track 1: r14_6000 -> stage2_r14_100hz (+2500 updates, full DR, yaw_hold=True)
STAGE2_R14_RECIPE = 'stage2_r14_100hz'
STAGE2_R14_GOAL_REVISION = 'F1-WALK-100HZ-v6-r14'
STAGE2_R14_EXPERIMENT_NAME = 'f1_walk_stage2_r14_100hz'
STAGE2_R14_ITERATIONS = 2500
STAGE2_R14_PARENT_ITERATION = 6000
STAGE2_R14_YAW_HOLD = True
STAGE2_R14_NOMINAL_ONLY = False

# Track 2: r18_7500 -> r18_ankle_safe_100hz (+2000 updates, nominal physics, yaw_hold=False)
R18_SAFE_RECIPE = 'r18_ankle_safe_100hz'
R18_SAFE_GOAL_REVISION = 'F1-WALK-100HZ-v6-r18'
R18_SAFE_EXPERIMENT_NAME = 'f1_walk_r18_ankle_safe_100hz'
R18_SAFE_ITERATIONS = 2000
R18_SAFE_PARENT_ITERATION = 1500
R18_SAFE_PARENT_CUMULATIVE = 7500
R18_SAFE_YAW_HOLD = False
R18_SAFE_NOMINAL_ONLY = True
