"""Owner-specified Stage 1 r14 continuation; safe to import before Isaac Gym."""

RECIPE = 'stage1_r14_ankle_safe_100hz'
TASK = 'f1_walk_stage1'
PROFILE = 'stage1_100hz_identified'
GOAL_REVISION = 'F1-WALK-100HZ-v7-r14-s1'
EXPERIMENT_NAME = 'f1_walk_stage1_r14_ankle_safe_100hz'
ITERATIONS = 2500
PARENT_ITERATION = 6000
PARENT_SHA256 = '161226c551f536fd0ee8246469db234c9373d2aa5aeb8c17176b8bb2097eb318'
ACTION_DELAY_MS = (5, 40)
FEEDBACK_DELAY_MS = (0, 40)
DELIVERY_TAU_S = 0.007
GAIT_TIME_RANGE = {
    'stand': [2, 3], 'walk_sagittal': [2, 6], 'walk_lateral': [2, 3],
    'rotate': [2, 3], 'walk_omnidirectional': [4, 6],
}
GAIT_MODES = ('walk_sagittal', 'walk_lateral', 'rotate', 'stand', 'walk_omnidirectional')
SWING_JOINT_DELTA = (-0.20, 0.05, -0.11, 0.28, -0.08, 0.0,
                     -0.20, -0.05, 0.11, 0.28, -0.08, 0.0)
# Monitoring thresholds are observations/alerts, never early-stop triggers.
MONITOR_EVERY_UPDATES = 500
MONITOR_THRESHOLDS = {
    'action_noise_std_range': [0.13, 0.16], 'feet_clearance_min': 0.055,
    'tracking_lin_vel_target': 0.85, 'ankle_pitch_soft_lower_target': -0.15,
}
ACCEPTANCE = {
    'lag_modes': ['play', 'train'], 'cases_complete': 9,
    'forward_vx_min': 0.22, 'lateral_and_cold_vy_min': 0.24,
    'turn_stop_abs_vx_max': 0.05,
    'step_uniformity': {'forward_window_s': [0.5, 10.0],
                        'relative_dx_deviation_max': 0.25, 'dz_min_m': 0.02},
    'ankle': {'oob_fraction_max': 0.0, 'pitch_floor_rad': -0.40,
              'below_floor_fraction_max': 0.01, 'below_floor_fraction_goal': 0.0,
              'joint_map_margin_min_rad': 0.08},
    'jacobian': {'stand_abs_d_lap_d_dq_lap': 0.35, 'walk_d_lhp_d_gy': 0.40,
                 'stand_impulse_ang_vel_norm': 1.10, 'walk_impulse_ang_vel_norm': 1.95},
    'stand_zero': {'start_time_s': 1.0, 'lap_des_pp_max_deg': 2.5,
                   'tau_sd_max_nm': 0.65},
}
