"""Fresh Stage 2 continuation from T218, reusing B's nominal/yaw-hold environment."""

from math import isclose

from humanoid.f1_s2_cycle58_spec import (
    ACCEPTANCE, ACTION_DELAY_MS, DELIVERY_TAU_S, EXPERIMENT_NAME, FEEDBACK_DELAY_MS,
    GOAL_REVISION, ITERATIONS, LATERAL_PROGRESS_BONUS_SCALE, MONITOR_EVERY_UPDATES,
    MONITOR_THRESHOLDS, PARENT_CUMULATIVE_ITERATIONS, PARENT_ITERATION, PARENT_SHA256,
    RECIPE, TASK,
)
from .f1_r14_hedge_100hz import F1Stage2R14NominalMildEnv, hedge_configs
from .f1_stage1_v2_100hz import _leaves


class F1Stage2FromT218Env(F1Stage2R14NominalMildEnv):
    """Inherited V3 constructor restores 7 ms AFTER identification injection."""
    pass


def stage2_from_t218_configs(physical):
    cfg, ppo = hedge_configs(physical, 'B')
    cfg.rewards.cycle_time = 0.58
    cfg.env.recipe = RECIPE
    cfg.env.goal_revision = GOAL_REVISION
    cfg.domain_rand.lag_timesteps_range = list(ACTION_DELAY_MS)
    cfg.domain_rand.dof_lag_timesteps_range = list(FEEDBACK_DELAY_MS)
    cfg.domain_rand.delivery_tau_d = DELIVERY_TAU_S
    cfg.rewards.lateral_progress_bonus_scale = LATERAL_PROGRESS_BONUS_SCALE
    ppo.runner.max_iterations = ITERATIONS
    ppo.runner.experiment_name = EXPERIMENT_NAME
    extra = dict(cfg.env.checkpoint_extra)
    extra.update({
        'cycle_time': cfg.rewards.cycle_time, 'recipe': RECIPE, 'init': 'weights_only_warm_start_t218_1500',
        'hedge_track': 'T218_STAGE2', 'reference_recipe': 'stage2_r14_nominal_mild_100hz',
        'parent_iteration': PARENT_ITERATION, 'parent_cumulative_iterations': PARENT_CUMULATIVE_ITERATIONS,
        'parent_sha256': PARENT_SHA256, 'parent_source_task_id': 'TASK_20261211_218',
        'cumulative_updates': PARENT_CUMULATIVE_ITERATIONS + ITERATIONS,
        'budget_updates': ITERATIONS, 'delay_curriculum': False,
        'final_delay_action_ms': list(ACTION_DELAY_MS),
        'final_delay_feedback_ms': list(FEEDBACK_DELAY_MS), 'delivery_tau_s_override': DELIVERY_TAU_S,
        'velocity_progress_bonus': {'pure_forward': 1.5, 'pure_lateral': LATERAL_PROGRESS_BONUS_SCALE, 'forward_turn': 0.5},
        'monitor_every_updates': MONITOR_EVERY_UPDATES, 'monitor_thresholds': dict(MONITOR_THRESHOLDS),
        'acceptance': ACCEPTANCE,
    })
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def assert_stage2_from_t218_deltas(physical, cfg, ppo):
    base, base_ppo = hedge_configs(physical, 'B')
    a, b = {}, {}
    _leaves(base, '', a)
    _leaves(cfg, '', b)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    expected = {'env.recipe', 'env.goal_revision', 'env.checkpoint_extra',
                'domain_rand.lag_timesteps_range', 'domain_rand.dof_lag_timesteps_range',
                'rewards.lateral_progress_bonus_scale', 'rewards.cycle_time'}
    if diff != expected:
        raise ValueError('T218 Stage 2 config delta differs: ' + str(sorted(diff ^ expected)))
    a, b = {}, {}
    _leaves(base_ppo, '', a)
    _leaves(ppo, '', b)
    if {k for k in set(a) | set(b) if a.get(k) != b.get(k)} != {'runner.experiment_name', 'runner.max_iterations'}:
        raise ValueError('Only budget and experiment directory may change in PPO')
    assert_stage2_from_t218_values(cfg, ppo)
    return sorted(diff)


def assert_stage2_from_t218_values(cfg, ppo, recipe=RECIPE, goal_revision=GOAL_REVISION,
                                  experiment_name=EXPERIMENT_NAME,
                                  action_delay_ms=ACTION_DELAY_MS, feedback_delay_ms=FEEDBACK_DELAY_MS):
    dr = cfg.domain_rand
    checks = [
        cfg.asset.name == TASK, cfg.env.recipe == recipe, cfg.env.goal_revision == goal_revision,
        cfg.env.nominal_identification is True, cfg.env.ankle_limit_enabled is False,
        not cfg.commands.heading_command and cfg.commands.yaw_hold,
        (cfg.commands.yaw_hold_gain, cfg.commands.yaw_hold_clip, cfg.commands.yaw_hold_turn_threshold) == (1.0, 0.25, 0.15),
        cfg.commands.gait_time_range['stand'] == [2, 3],
        list(cfg.commands.ranges.lin_vel_x) == [0.1, 0.4],
        list(cfg.commands.ranges.lin_vel_y) == [-0.4, 0.4],
        list(cfg.commands.ranges.ang_vel_yaw) == [-0.6, 0.6],
        (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max, cfg.rewards.cycle_time) == (0.02, 0.04, 0.58),
        (cfg.rewards.forward_progress_bonus_scale, cfg.rewards.lateral_progress_bonus_scale,
         cfg.rewards.forward_turn_progress_bonus_scale) == (1.5, LATERAL_PROGRESS_BONUS_SCALE, 0.5),
        (cfg.rewards.scales.ankle_pitch_soft_lower, cfg.rewards.scales.ankle_motor_margin) == (-0.5, -0.5),
        (cfg.rewards.ankle_pitch_soft_lower_rad, cfg.rewards.ankle_pitch_soft_lower_scale_rad) == (-0.38, 0.05),
        (cfg.rewards.ankle_motor_margin_threshold_rad, cfg.rewards.ankle_motor_margin_scale_rad) == (0.35, 0.10),
        cfg.rewards.scales.lateral_swing_direction == 0.0 and cfg.rewards.scales.joint_symmetry == 0.0,
        dr.add_lag and dr.add_dof_lag and dr.randomize_lag_timesteps and dr.randomize_dof_lag_timesteps,
        not dr.randomize_lag_timesteps_perstep and not dr.randomize_dof_lag_timesteps_perstep,
        list(dr.lag_timesteps_range) == list(action_delay_ms),
        list(dr.dof_lag_timesteps_range) == list(feedback_delay_ms),
        dr.enable_delivery and isclose(dr.delivery_tau_d, DELIVERY_TAU_S),
        cfg.env.observation_history_stride == 2 and isclose(cfg.sim.dt * cfg.control.decimation, 0.01),
        ppo.seed == 5 and ppo.runner.policy_class_name == 'ActorCriticF1Equivariant',
        ppo.runner.max_iterations == ITERATIONS and ppo.runner.experiment_name == experiment_name,
        cfg.env.checkpoint_extra['delay_curriculum'] is False,
        cfg.env.checkpoint_extra['parent_sha256'] == PARENT_SHA256,
    ]
    if not all(checks):
        raise ValueError('Effective T218 Stage 2 mismatch: ' + str([i for i, ok in enumerate(checks) if not ok]))


def register_stage2_from_t218_task(physical):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    cfg, ppo = stage2_from_t218_configs(physical)
    assert_stage2_from_t218_deltas(physical, cfg, ppo)
    register_policy_class()
    task_registry.register(TASK, F1Stage2FromT218Env, cfg, ppo)
    return task_registry
