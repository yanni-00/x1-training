"""Pure-Python / PyTorch specification for F1 100 Hz Stage 2 v2 low-lift continuation (no Isaac Gym).

Aligned to Q3 X1 success route Stage 2 (v5_copy) + F1 parallel ankle hardware constraints:
  1. Weights-only warm-start from verified Stage 1 v2 base model_3000.pt (9000 cumulative
     updates; 9/9 play & train-lag pass, 0% ankle map OOB), +2500 updates directly at full
     identified delay (action [2,12] ms, feedback [0,10] ms, ankle delivery tau = 2 ms).
  2. Q3 Stage 2 low-lift & slow-speed narrowing:
       - target_feet_height = [0.02, 0.04] m (cycle_time = 0.7 s unchanged)
       - lin_vel_x = [0.1, 0.4] m/s (forward-only slow range, continuous sampling)
       - heading_command = False (direct wz matching deployment)
       - yaw_hold = True (gain = 1.0, clip = 0.25, |raw_yaw_cmd| > 0.15 turning passthrough,
         edge recenter on turn->straight) WITH raw_yaw_cmd stand/mode gating across all
         phase, reward, posture, and velocity-progress hooks.
       - Q3 short stand durations: stand [2,3], lateral [2,3], rotate [2,3], omni [4,6],
         sagittal [2,6].
  3. Gentle lateral speed improvement without high-lift foot swing:
       - lateral_swing_direction = 0.0 (keeps old air_time^2*60 high-lift patch disabled)
       - symmetric body-velocity linear progress bonus: fwd=1.0, lat=0.6, fwd+turn=0.5
         (depends strictly on measured base_lin_vel, gated by raw_yaw_cmd).
  4. Retains all F1 hardware safety invariants from Stage 1 v2:
       - NO hard q_des clamping (ankle_limit_enabled = False)
       - Dual measured-pose ankle constraints (pitch >= -0.38 rad, motor_margin >= 0.35 rad)
       - Level-foot swing reference delta (-0.20 / +0.28 / -0.08 rad)
       - ActorCriticF1Equivariant exact L/R mirror symmetry.
"""

import math

from humanoid.f1_stage1_v2_spec import (
    ANKLE_LIMIT_JOINT_LIMIT_RAD,
    ANKLE_MOTOR_MARGIN_SCALE_RAD,
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_JOINTS,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PROFILE,
    SWING_JOINT_DELTA,
    ankle_motor_margin_term,
    ankle_pitch_soft_lower_term,
    symmetric_velocity_progress_bonus,
)

TASK = 'f1_walk_stage2'
RECIPE = 'stage2_v2_100hz'
GOAL_REVISION = 'F1-WALK-100HZ-v4'
EXPERIMENT_NAME = 'f1_walk_stage2_v2_100hz'
ITERATIONS = 2500
PARENT_ITERATION = 3000
PARENT_CUMULATIVE_ITERATIONS = 9000

FORWARD_VX_RANGE = (0.1, 0.4)
TARGET_FEET_HEIGHT = 0.02
TARGET_FEET_HEIGHT_MAX = 0.04
CYCLE_TIME_S = 0.7

HEADING_COMMAND = False
YAW_HOLD = True
YAW_HOLD_GAIN = 1.0
YAW_HOLD_CLIP = 0.25
YAW_HOLD_TURN_THRESHOLD = 0.15

GAIT_MODES = (
    'walk_sagittal',
    'walk_lateral',
    'rotate',
    'stand',
    'walk_omnidirectional',
)
GAIT_TIME_RANGE = {
    'walk_sagittal': [2, 6],
    'walk_lateral': [2, 3],
    'rotate': [2, 3],
    'stand': [2, 3],
    'walk_omnidirectional': [4, 6],
}

FORWARD_PROGRESS_BONUS_SCALE = 1.0
LATERAL_PROGRESS_BONUS_SCALE = 0.6
FORWARD_TURN_PROGRESS_BONUS_SCALE = 0.5
JOINT_SYMMETRY_WEIGHT = 0.0


def wrap_to_pi_torch(angles):
    """Wrap angles in radians to (-pi, pi] without Isaac Gym dependency."""
    import torch  # lazy: isaacgym must import before torch in the training entry
    return torch.remainder(angles + math.pi, 2.0 * math.pi) - math.pi


def compute_stand_command_mask(commands, raw_yaw_cmd, threshold=0.05, yaw_hold=True):
    """Determine stand mask using raw user yaw command so yaw_hold never breaks stand gates."""
    import torch
    if yaw_hold:
        raw_cmd = torch.stack((commands[:, 0], commands[:, 1], raw_yaw_cmd), dim=1)
    else:
        raw_cmd = commands[:, :3]
    return torch.norm(raw_cmd, dim=1) <= float(threshold)


def compute_yaw_hold_command(
    raw_yaw_cmd,
    anchor_yaw,
    yaw_now,
    prev_turning,
    gain=YAW_HOLD_GAIN,
    clip_val=YAW_HOLD_CLIP,
    turn_threshold=YAW_HOLD_TURN_THRESHOLD,
):
    """Q3 v5_copy yaw_hold update with edge recentering on turn -> straight transition."""
    import torch
    turning = torch.abs(raw_yaw_cmd) > float(turn_threshold)
    recenter = (~turning) & prev_turning
    new_anchor = torch.where(recenter, yaw_now, anchor_yaw)
    hold_wz = torch.clamp(
        float(gain) * wrap_to_pi_torch(new_anchor - yaw_now),
        -float(clip_val),
        float(clip_val),
    )
    injected_wz = torch.where(turning, raw_yaw_cmd, hold_wz)
    return injected_wz, new_anchor, turning.clone()


def stage2_velocity_progress_bonus(
    commands,
    raw_yaw_cmd,
    base_lin_vel,
    threshold=0.05,
    yaw_hold=True,
    forward_scale=FORWARD_PROGRESS_BONUS_SCALE,
    lateral_scale=LATERAL_PROGRESS_BONUS_SCALE,
    forward_turn_scale=FORWARD_TURN_PROGRESS_BONUS_SCALE,
):
    """Body-velocity progress bonus gated by raw_yaw_cmd so yaw_hold does not demote pure modes."""
    import torch
    if yaw_hold:
        gated_commands = torch.stack((commands[:, 0], commands[:, 1], raw_yaw_cmd), dim=1)
    else:
        gated_commands = commands[:, :3]
    return symmetric_velocity_progress_bonus(
        gated_commands,
        base_lin_vel,
        threshold=threshold,
        forward_scale=forward_scale,
        lateral_scale=lateral_scale,
        forward_turn_scale=forward_turn_scale,
    )
