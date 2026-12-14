"""Pure-Python / PyTorch specification for F1 100 Hz Stage 2 v3 robust-delay continuation (no Isaac Gym).

Designed directly from 2026-12-10 three-way real-robot A/B/C forensics
(r18_7500 vs stage1_v2_9000 vs stage2_v2_11500):
  * r18_7500 ([5,40]/[0,40] ms + 7 ms ankle LPF) stood solidly and walked smoothly
    through startup (+0.75 s pitch within +/-2 deg, hip effort 19.9 Nm rms), failing
    only because it lacked measured-pose ankle constraints (hit -0.538 rad near dead-center).
  * stage1_v2_9000 and stage2_v2_11500 ([2,12]/[0,10] ms + 2 ms ankle LPF) achieved
    0.0% ankle OOB and -0.02 deg/s yaw drift in sim, but the tight delay/filter budget
    allowed PPO to learn 2-6x higher high-frequency feedback gains (|d_lap/d_dq_lap| 0.75
    vs r18 0.22; walking d_lhp/d_gy 0.58-0.64 vs r18 0.30), triggering 3-5 Hz closed-loop
    self-excitation on the real robot.

Stage 2 v3 merges both strengths from stage2_v2_11500 (model_2500.pt, 11500 cumulative):
  1. Restore r18 real-robot-validated delay & delivery phase margin via a smooth 3-segment
     2000-update ramp (preventing cold-jump collapse from 12 ms -> 40 ms):
       - d1: action [5, 20] ms, feedback [0, 15] ms  (500 updates)
       - d2: action [5, 30] ms, feedback [0, 25] ms  (500 updates)
       - d3: action [5, 40] ms, feedback [0, 40] ms  (1000 updates)
     with ankle torque delivery_tau_d = 0.007 s (7 ms) throughout.
  2. Restore stand duration from [2, 3] s to [4, 5] s to eliminate the 2x stand_zero
     micro-oscillation regression seen in stage2_v2_11500 (7.60 deg vs 3.75 deg).
  3. Keep every other Stage 2 v2 invariant unchanged (new identification DR, low-lift
     [0.02, 0.04] m, lin_vel_x [0.1, 0.4], heading=False, yaw_hold=True + raw_yaw_cmd
     stand/mode gates, fwd/lat/turn=1.0/0.6/0.5, lateral_swing_direction=0.0, dual
     measured-pose ankle constraints, unclamped q_des, ActorCriticF1Equivariant).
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
    HEADING_COMMAND,
    JOINT_SYMMETRY_WEIGHT,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PROFILE,
    SWING_JOINT_DELTA,
    TARGET_FEET_HEIGHT,
    TARGET_FEET_HEIGHT_MAX,
    TASK,
    YAW_HOLD,
    YAW_HOLD_CLIP,
    YAW_HOLD_GAIN,
    YAW_HOLD_TURN_THRESHOLD,
)

RECIPE = 'stage2_v3_100hz'
GOAL_REVISION = 'F1-WALK-100HZ-v5'
EXPERIMENT_NAME = 'f1_walk_stage2_v3_100hz'
PARENT_ITERATION = 2500
PARENT_CUMULATIVE_ITERATIONS = 11500

# Route B Stage 2: direct full-delay [5,40]/[0,40] ms + 7 ms continuation from Stage 1 v3 model_3000.pt
ROUTE_B_EXPERIMENT_NAME = 'f1_walk_stage2_v3_route_b_100hz'
ROUTE_B_ITERATIONS = 2500
ROUTE_B_PARENT_RECIPE = 'stage1_v3_100hz'
ROUTE_B_PARENT_ITERATION = 3000
ROUTE_B_PARENT_CUMULATIVE_ITERATIONS = 9000

DELIVERY_TAU_S = 0.007
FINAL_ACTION_DELAY_MS = (5, 40)
FINAL_FEEDBACK_DELAY_MS = (0, 40)

DELAY_SEGMENTS = (
    {'name': 'd1', 'action_ms': (5, 20), 'feedback_ms': (0, 15), 'iterations': 500},
    {'name': 'd2', 'action_ms': (5, 30), 'feedback_ms': (0, 25), 'iterations': 500},
    {'name': 'd3', 'action_ms': (5, 40), 'feedback_ms': (0, 40), 'iterations': 1000},
)
ITERATIONS = sum(seg['iterations'] for seg in DELAY_SEGMENTS)

GAIT_TIME_RANGE = {
    'walk_sagittal': [2, 6],
    'walk_lateral': [2, 3],
    'rotate': [2, 3],
    'stand': [4, 5],
    'walk_omnidirectional': [4, 6],
}

# Offline pre-deployment Jacobian stability gates (benchmarked against r18_7500)
JACOBIAN_GATES = {
    'stand_abs_d_lap_d_dq_lap_max': 0.35,   # r18=0.223, s2_v2=0.749
    'walk_d_lhp_d_gy_max': 0.40,            # r18=0.296, s2_v2=0.578
    'stand_impulse_ang_vel_norm_max': 1.10, # r18=0.955, s2_v2=1.333
    'walk_impulse_ang_vel_norm_max': 1.95,  # r18=1.736, s2_v2=2.257
    'sim_stand_zero_lap_des_pp_deg_max': 3.5,
    'sim_stand_zero_lap_tau_sd_nm_max': 0.85,
}
