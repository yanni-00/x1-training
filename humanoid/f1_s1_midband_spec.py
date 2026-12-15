"""Owner-specified T218 Stage 2; latest override is [5,30]/[0,30] ms + 7 ms LPF."""

RECIPE = 's1_midband_100hz'
TASK = 'f1_walk_stage2'
GOAL_REVISION = 'F1-WALK-100HZ-s1_midband'
EXPERIMENT_NAME = 'f1_walk_s1_midband_100hz'
ITERATIONS = 2000
PARENT_ITERATION = 1500
PARENT_CUMULATIVE_ITERATIONS = 7500
PARENT_SHA256 = '486417b8a72c9c4616ba05ee26a6d2c254ca840b2cba0989e63de7dee6f132a5'
ACTION_DELAY_MS = (12, 25)
FEEDBACK_DELAY_MS = (8, 25)
DELIVERY_TAU_S = 0.007
LATERAL_PROGRESS_BONUS_SCALE = 0.6
MONITOR_EVERY_UPDATES = 400
MONITOR_THRESHOLDS = {'action_noise_std_range': [0.13, 0.16],
                      'feet_clearance_min': 0.055, 'tracking_lin_vel_target': 0.80}
ACCEPTANCE = {
    'lag_modes': ['play', 'train'], 'cases_complete': 9,
    'forward_vx_min': 0.22, 'lateral_and_cold_vy_min': 0.24, 'turn_stop_abs_vx_max': 0.05,
    'step_uniformity': {'forward_window_s': [0.5, 10.0], 'required_period': 1,
                        'no_three_step_scuff': True, 'no_short_step_pattern': True},
    'ankle': {'oob_fraction_max': 0.0, 'stance_pitch_floor_rad': -0.40,
              'stance_below_floor_fraction_max': 0.01, 'joint_map_margin_min_rad': 0.06},
    'jacobian': {'stand_abs_d_lap_d_dq_lap': 0.26, 'walk_d_lhp_d_gy': 0.40,
                 'stand_impulse_ang_vel_norm': 1.10, 'walk_impulse_ang_vel_norm': 1.95},
    'stand_zero': {'landing_window_s': [0.5, 1.0], 'landing_lap_des_pp_max_deg': 3.5,
                   'landing_tau_sd_max_nm': 0.85, 'steady_start_time_s': 1.5,
                   'steady_lap_des_pp_max_deg': 0.5},
}
