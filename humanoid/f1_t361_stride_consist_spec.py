"""Spec and pure-PyTorch reward math for T361 Plan A (stride-consistency polish).

Preserves every T361 delay ([5,30]/[0,30] ms), LPF (7 ms), nominal physics,
gait timing (cycle_time=0.7 s, window [0.02, 0.04] m), orientation (1.0),
vel_mismatch_exp (0.5), and measured ankle constraint unchanged.

Adds ONLY two strictly steady-pure-forward-gated rewards targeting the
~0.78-0.84 Hz Period-2 long/short stride bifurcation:
  1. stride_consistency: touchdown-updated pelvis-frame double-foot reach
     consistency against both same-foot and opposite-foot previous touchdowns.
  2. forward_vel_smooth: deviation of instantaneous forward velocity vx from
     its 1-gait-cycle (0.7 s) EMA.
"""

import math
import torch

RECIPE = 'stage2_t361_stride_consist_100hz'
TASK = 'f1_walk_stage2'
GOAL_REVISION = 'F1-WALK-100HZ-t361-stride-consist-A'
EXPERIMENT_NAME = 'f1_walk_stage2_t361_stride_consist_100hz'
ITERATIONS = 1500
PARENT_ITERATION = 2000
PARENT_CUMULATIVE_ITERATIONS = 9500
PARENT_SHA256 = '844c3225cc10f099f92538955fc1f48e54a907e9d3694ebbe3b9ce0ffc5f75d9'
PARENT_SOURCE_TASK_ID = 'TASK_20261211_361'

# Pure-forward steady gate (zero effect on stand, startup, lateral, or turning).
PURE_FWD_VX_MIN = 0.15
PURE_FWD_VY_MAX = 0.02
PURE_FWD_WZ_MAX = 0.05
PURE_FWD_CMD_DELTA_MAX = 1e-3
STEADY_SEED_MIN_S = 0.50
STEADY_PENALTY_MIN_S = 1.00

# Touchdown detection thresholds (aligned with feet_clearance & judge_metrics).
CONTACT_FORCE_N = 5.0
MIN_STANCE_STEPS = 5
MIN_AIR_STEPS = 5

# Reward scales & normalization (calibrated against T361 play vs train2920):
#   uniform play:  ~ -0.018 /s (stride) + -0.05 /s (vx_smooth) = -0.07 /s
#   Period-2 29/20: ~ -0.60 /s (stride) + -0.19 /s (vx_smooth) = -0.79 /s
#   worst-case cap:  -1.20 /s + -0.60 /s = -1.80 /s (< ~2.5 /s stand-still gap).
STRIDE_CONSISTENCY_WEIGHT = -0.15
STRIDE_TOL_M = 0.04
STRIDE_MAX_RAW = 8.0

FORWARD_VEL_SMOOTH_WEIGHT = -0.15
FORWARD_VEL_SMOOTH_TOL_MPS = 0.05
FORWARD_VEL_SMOOTH_MAX_RAW = 4.0
FORWARD_VEL_EMA_TAU_S = 0.70


def compute_pure_forward_mask(
    commands: torch.Tensor,
    raw_yaw_cmd: torch.Tensor,
    yaw_hold: bool,
    vx_min: float = PURE_FWD_VX_MIN,
    vy_max: float = PURE_FWD_VY_MAX,
    wz_max: float = PURE_FWD_WZ_MAX,
) -> torch.Tensor:
    """Return bool mask (N,) True strictly on pure-forward walking commands."""
    eff_wz = raw_yaw_cmd if yaw_hold else commands[:, 2]
    return (
        (commands[:, 0] >= vx_min)
        & (commands[:, 1].abs() <= vy_max)
        & (eff_wz.abs() <= wz_max)
    )


def forward_heading_xy_from_quat(base_quat: torch.Tensor) -> torch.Tensor:
    """Extract horizontal unit forward vector (N, 2) from xyzw quaternion (N, 4)."""
    qx, qy, qz, qw = base_quat[:, 0], base_quat[:, 1], base_quat[:, 2], base_quat[:, 3]
    fx = 1.0 - 2.0 * (qy * qy + qz * qz)
    fy = 2.0 * (qx * qy + qw * qz)
    norm = torch.sqrt(fx * fx + fy * fy).clamp(min=1e-6)
    return torch.stack((fx / norm, fy / norm), dim=-1)


def init_stride_consist_state(num_envs: int, device) -> dict:
    """Allocate per-env state tensors for Plan A stride consistency & vx smooth."""
    return {
        'steady_fwd_time': torch.zeros(num_envs, dtype=torch.float32, device=device),
        'prev_cmd_x': torch.zeros(num_envs, dtype=torch.float32, device=device),
        'stance_steps': torch.zeros((num_envs, 2), dtype=torch.int32, device=device),
        'air_steps': torch.zeros((num_envs, 2), dtype=torch.int32, device=device),
        'in_air': torch.zeros((num_envs, 2), dtype=torch.bool, device=device),
        'last_sep': torch.zeros((num_envs, 2), dtype=torch.float32, device=device),
        'has_sep': torch.zeros((num_envs, 2), dtype=torch.bool, device=device),
        'held_err': torch.zeros(num_envs, dtype=torch.float32, device=device),
        'vx_ema': torch.zeros(num_envs, dtype=torch.float32, device=device),
        'vx_smooth_err': torch.zeros(num_envs, dtype=torch.float32, device=device),
    }


def reset_stride_consist_state(state: dict, env_ids: torch.Tensor, base_vx: torch.Tensor = None):
    """Zero all Plan A buffers for the specified environment indices."""
    if len(env_ids) == 0:
        return
    state['steady_fwd_time'][env_ids] = 0.0
    state['prev_cmd_x'][env_ids] = 0.0
    state['stance_steps'][env_ids] = 0
    state['air_steps'][env_ids] = 0
    state['in_air'][env_ids] = False
    state['last_sep'][env_ids] = 0.0
    state['has_sep'][env_ids] = False
    state['held_err'][env_ids] = 0.0
    if base_vx is not None:
        state['vx_ema'][env_ids] = base_vx[env_ids]
    else:
        state['vx_ema'][env_ids] = 0.0
    state['vx_smooth_err'][env_ids] = 0.0


def update_stride_consist_state(
    state: dict,
    dt: float,
    commands: torch.Tensor,
    raw_yaw_cmd: torch.Tensor,
    yaw_hold: bool,
    base_quat: torch.Tensor,
    base_lin_vel: torch.Tensor,
    feet_pos_xy: torch.Tensor,
    feet_contact_fz: torch.Tensor,
    stride_tol_m: float = STRIDE_TOL_M,
    stride_max_raw: float = STRIDE_MAX_RAW,
    vx_smooth_tol: float = FORWARD_VEL_SMOOTH_TOL_MPS,
    vx_smooth_max_raw: float = FORWARD_VEL_SMOOTH_MAX_RAW,
    vx_ema_tau_s: float = FORWARD_VEL_EMA_TAU_S,
    seed_min_s: float = STEADY_SEED_MIN_S,
    penalty_min_s: float = STEADY_PENALTY_MIN_S,
    contact_force_n: float = CONTACT_FORCE_N,
    min_stance_steps: int = MIN_STANCE_STEPS,
    min_air_steps: int = MIN_AIR_STEPS,
):
    """Advance Plan A stride-consistency & vx-smoothness trackers by one policy step.

    Args:
        feet_pos_xy: (N, 2, 2) world XY positions of [left, right] feet.
        feet_contact_fz: (N, 2) vertical contact forces (N) of [left, right] feet.
    """
    pure_fwd = compute_pure_forward_mask(commands, raw_yaw_cmd, yaw_hold)
    cmd_changed = (commands[:, 0] - state['prev_cmd_x']).abs() > PURE_FWD_CMD_DELTA_MAX
    clear_mask = (~pure_fwd) | cmd_changed

    if clear_mask.any():
        clear_ids = clear_mask.nonzero(as_tuple=False).flatten()
        reset_stride_consist_state(state, clear_ids, base_lin_vel[:, 0])

    state['prev_cmd_x'][:] = commands[:, 0]
    state['steady_fwd_time'][:] = torch.where(
        pure_fwd, state['steady_fwd_time'] + dt, torch.zeros_like(state['steady_fwd_time'])
    )

    # 1. Forward velocity 1-cycle EMA & squared smoothness error (active after penalty_min_s).
    alpha = 1.0 - math.exp(-dt / max(vx_ema_tau_s, 1e-4))
    vx = base_lin_vel[:, 0]
    state['vx_ema'][:] = torch.where(
        pure_fwd,
        (1.0 - alpha) * state['vx_ema'] + alpha * vx,
        vx,
    )
    steady_pen = pure_fwd & (state['steady_fwd_time'] >= penalty_min_s)
    vx_err = ((vx - state['vx_ema']) / vx_smooth_tol).square().clamp(0.0, vx_smooth_max_raw)
    state['vx_smooth_err'][:] = torch.where(steady_pen, vx_err, torch.zeros_like(vx_err))

    # 2. Touchdown-triggered double-foot forward separation consistency.
    steady_seed = pure_fwd & (state['steady_fwd_time'] >= seed_min_s)
    fwd_xy = forward_heading_xy_from_quat(base_quat)  # (N, 2)
    contact = feet_contact_fz >= contact_force_n  # (N, 2)

    for side in (0, 1):
        other = 1 - side
        in_c = contact[:, side]
        was_air = state['in_air'][:, side]

        # Touchdown event: was in air for >= min_air_steps and just made contact.
        td = was_air & in_c & (state['air_steps'][:, side] >= min_air_steps)

        # Update air/stance state machine.
        enter_air = (~was_air) & (~in_c) & (state['stance_steps'][:, side] >= min_stance_steps)
        stay_air = was_air & (~in_c)
        now_air = enter_air | stay_air

        state['stance_steps'][:, side] = torch.where(
            (~was_air) & in_c,
            state['stance_steps'][:, side] + 1,
            torch.where(in_c, torch.ones_like(state['stance_steps'][:, side]), torch.zeros_like(state['stance_steps'][:, side])),
        )
        state['air_steps'][:, side] = torch.where(
            stay_air,
            state['air_steps'][:, side] + 1,
            torch.where(enter_air, torch.ones_like(state['air_steps'][:, side]), torch.zeros_like(state['air_steps'][:, side])),
        )
        state['in_air'][:, side] = now_air

        # Compute forward separation of touching foot ahead of stance foot.
        rel_xy = feet_pos_xy[:, side, :] - feet_pos_xy[:, other, :]  # (N, 2)
        sep_fwd = rel_xy[:, 0] * fwd_xy[:, 0] + rel_xy[:, 1] * fwd_xy[:, 1]

        valid_td = td & steady_seed
        if valid_td.any():
            has_same = state['has_sep'][:, side]
            has_other = state['has_sep'][:, other]
            err_same = ((sep_fwd - state['last_sep'][:, side]) / stride_tol_m).square()
            err_other = ((sep_fwd - state['last_sep'][:, other]) / stride_tol_m).square()

            both = has_same & has_other
            only_same = has_same & (~has_other)
            only_other = (~has_same) & has_other
            raw_err = torch.zeros_like(sep_fwd)
            raw_err = torch.where(both, 0.5 * (err_same + err_other), raw_err)
            raw_err = torch.where(only_same, err_same, raw_err)
            raw_err = torch.where(only_other, err_other, raw_err)
            raw_err = raw_err.clamp(0.0, stride_max_raw)

            pen_td = valid_td & steady_pen & (has_same | has_other)
            state['held_err'][:] = torch.where(pen_td, raw_err, state['held_err'])
            state['last_sep'][:, side] = torch.where(valid_td, sep_fwd, state['last_sep'][:, side])
            state['has_sep'][:, side] = state['has_sep'][:, side] | valid_td

    state['held_err'][:] = torch.where(steady_pen, state['held_err'], torch.zeros_like(state['held_err']))
