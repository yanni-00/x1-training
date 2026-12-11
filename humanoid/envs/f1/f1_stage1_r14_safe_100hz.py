"""Stage 1 r14: nominal identified joints, fixed wide delays, measured ankle rewards."""

from math import isclose

from humanoid.f1_contract import ROBOT_CONTRACT
from humanoid.f1_stage1_r14_safe_spec import (
    ACCEPTANCE, ACTION_DELAY_MS, DELIVERY_TAU_S, EXPERIMENT_NAME, FEEDBACK_DELAY_MS,
    GAIT_MODES, GAIT_TIME_RANGE, GOAL_REVISION, ITERATIONS, MONITOR_EVERY_UPDATES,
    MONITOR_THRESHOLDS, PARENT_ITERATION, PARENT_SHA256, PROFILE, RECIPE,
    SWING_JOINT_DELTA, TASK,
)
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_stage1_v2_100hz import F1Stage1V2Cfg, _leaves, stage1_v2_configs
from .f1_stage1_v3_100hz import F1Stage1V3Env


class F1Stage1R14SafeCfg(F1Stage1V2Cfg):
    class env(F1Stage1V2Cfg.env):
        recipe = RECIPE
        goal_revision = GOAL_REVISION
        nominal_identification = True
        ankle_limit_enabled = False

    class commands(F1Stage1V2Cfg.commands):
        heading_command = True
        yaw_hold = False
        gait = list(GAIT_MODES)
        gait_time_range = {k: list(v) for k, v in GAIT_TIME_RANGE.items()}

    class rewards(F1Stage1V2Cfg.rewards):
        forward_progress_bonus_scale = 1.5

    class domain_rand(F1Stage1V2Cfg.domain_rand):
        enable_delivery = True
        delivery_tau_d = DELIVERY_TAU_S
        lag_timesteps_range = list(ACTION_DELAY_MS)
        dof_lag_timesteps_range = list(FEEDBACK_DELAY_MS)


class F1Stage1R14SafeEnv(F1Stage1V3Env):
    """V3 constructor restores 7 ms LPF after apply_identification; no curriculum."""
    pass


def stage1_r14_safe_configs(physical, iterations=ITERATIONS):
    if physical.get('profile') != PROFILE or int(iterations) <= 0:
        raise ValueError('Expected identified 100 Hz profile and positive budget')
    base, ppo = stage1_v2_configs(physical, delay_curriculum=False)
    cfg = F1Stage1R14SafeCfg()
    cfg.asset.file = base.asset.file
    cfg.control.stiffness = dict(base.control.stiffness)
    cfg.control.damping = dict(base.control.damping)
    cfg.env.num_envs = base.env.num_envs
    dr = cfg.domain_rand
    dr.add_lag = dr.randomize_lag_timesteps = True
    dr.add_dof_lag = dr.randomize_dof_lag_timesteps = True
    dr.randomize_lag_timesteps_perstep = dr.randomize_dof_lag_timesteps_perstep = False
    ppo.runner.max_iterations = int(iterations)
    ppo.runner.experiment_name = EXPERIMENT_NAME
    extra = dict(base.env.checkpoint_extra)
    extra.update({
        'recipe': RECIPE, 'init': 'warm_start_r14_6000',
        'parent_iteration': PARENT_ITERATION, 'parent_sha256': PARENT_SHA256,
        'cumulative_updates': PARENT_ITERATION + int(iterations),
        'budget_updates': int(iterations), 'nominal_identification': True,
        'delay_curriculum': False, 'delay_segments': None, 'segment_iterations': None,
        'final_delay_action_ms': list(ACTION_DELAY_MS),
        'final_delay_feedback_ms': list(FEEDBACK_DELAY_MS),
        'delivery_tau_s_override': DELIVERY_TAU_S,
        'velocity_progress_bonus': {'pure_forward': 1.5, 'pure_lateral': 1.0, 'forward_turn': 0.5},
        'gait_time_range': {k: list(v) for k, v in GAIT_TIME_RANGE.items()},
        'monitor_every_updates': MONITOR_EVERY_UPDATES,
        'monitor_thresholds': dict(MONITOR_THRESHOLDS), 'acceptance': ACCEPTANCE,
    })
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def assert_stage1_r14_safe_deltas(base, cfg, ppo, expected_iterations=ITERATIONS):
    a, b = {}, {}
    _leaves(base, '', a)
    _leaves(cfg, '', b)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    allowed = {
        'env.recipe', 'env.goal_revision', 'env.checkpoint_extra',
        'env.nominal_identification', 'commands.gait', 'commands.gait_time_range',
        'rewards.forward_progress_bonus_scale', 'domain_rand.enable_delivery',
        'domain_rand.delivery_tau_d', 'domain_rand.lag_timesteps_range',
        'domain_rand.dof_lag_timesteps_range',
    }
    if diff - allowed:
        raise ValueError('Undeclared Stage 1 r14 safe deltas: ' + str(sorted(diff - allowed)))
    assert_stage1_r14_safe_values(cfg, ppo, expected_iterations)
    return diff


def assert_stage1_r14_safe_values(cfg, ppo, expected_iterations=ITERATIONS):
    """Effective values gate also usable after runtime identification injection."""
    checks = [
        cfg.env.recipe == RECIPE, cfg.env.goal_revision == GOAL_REVISION,
        cfg.env.nominal_identification is True, cfg.env.ankle_limit_enabled is False,
        cfg.env.num_envs == 4096, ppo.seed == 5,
        isclose(cfg.sim.dt * cfg.control.decimation, POLICY_DT),
        cfg.env.observation_history_stride == 2,
        cfg.commands.heading_command is True, cfg.commands.yaw_hold is False,
        not cfg.commands.curriculum, list(cfg.commands.gait) == list(GAIT_MODES),
        cfg.commands.gait_time_range == GAIT_TIME_RANGE,
        list(cfg.commands.ranges.lin_vel_x) == [-0.4, 1.2],
        list(cfg.commands.ranges.lin_vel_y) == [-0.4, 0.4],
        list(cfg.commands.ranges.ang_vel_yaw) == [-0.6, 0.6],
        (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max,
         cfg.rewards.cycle_time) == (0.03, 0.06, 0.7),
        list(cfg.rewards.final_swing_joint_delta_pos) == list(SWING_JOINT_DELTA),
        cfg.rewards.forward_progress_bonus_scale == 1.5,
        cfg.rewards.lateral_progress_bonus_scale == 1.0,
        cfg.rewards.forward_turn_progress_bonus_scale == 0.5,
        cfg.rewards.scales.lateral_swing_direction == 0.0,
        cfg.rewards.scales.joint_symmetry == 0.0,
        (cfg.rewards.ankle_pitch_soft_lower_rad, cfg.rewards.ankle_pitch_soft_lower_scale_rad,
         cfg.rewards.scales.ankle_pitch_soft_lower) == (-0.38, 0.05, -1.0),
        (cfg.rewards.ankle_motor_margin_threshold_rad, cfg.rewards.ankle_motor_margin_scale_rad,
         cfg.rewards.scales.ankle_motor_margin) == (0.35, 0.10, -1.0),
        cfg.domain_rand.add_lag and cfg.domain_rand.add_dof_lag,
        cfg.domain_rand.randomize_lag_timesteps and cfg.domain_rand.randomize_dof_lag_timesteps,
        not cfg.domain_rand.randomize_lag_timesteps_perstep,
        not cfg.domain_rand.randomize_dof_lag_timesteps_perstep,
        list(cfg.domain_rand.lag_timesteps_range) == list(ACTION_DELAY_MS),
        list(cfg.domain_rand.dof_lag_timesteps_range) == list(FEEDBACK_DELAY_MS),
        cfg.domain_rand.enable_delivery and isclose(cfg.domain_rand.delivery_tau_d, DELIVERY_TAU_S),
        ppo.runner.policy_class_name == 'ActorCriticF1Equivariant',
        ppo.runner.experiment_name == EXPERIMENT_NAME,
        ppo.runner.max_iterations == expected_iterations,
        cfg.env.checkpoint_extra['delay_curriculum'] is False,
        cfg.env.checkpoint_extra['parent_sha256'] == PARENT_SHA256,
    ]
    if not all(checks):
        raise ValueError('Stage 1 r14 safe spec mismatch at checks ' + str([i for i, ok in enumerate(checks) if not ok]))


def assert_nominal_identification(cfg, physical, delivery_tau_s=DELIVERY_TAU_S):
    """Validate effective post-construction physical ranges, gains, and ankle LPF."""
    dr = cfg.domain_rand
    if not cfg.env.nominal_identification or not isclose(dr.delivery_tau_d, delivery_tau_s):
        raise ValueError('Effective nominal flag or ankle LPF mismatch')
    for idx, name in enumerate(ROBOT_CONTRACT['joint_names']):
        ref = physical['joints'][name]
        for field in ('coulomb', 'viscous'):
            if list(dr.identified_friction_ranges[name][field]) != [ref[field], ref[field]]:
                raise ValueError('Identification DR must collapse to nominal: ' + name + '.' + field)
        if list(getattr(dr, 'joint_%d_armature_range' % (idx + 1))) != [ref['armature'], ref['armature']]:
            raise ValueError('Armature DR must collapse to nominal: ' + name)
    if cfg.control.stiffness != physical['control']['stiffness'] or cfg.control.damping != physical['control']['damping']:
        raise ValueError('Effective PD gains must match the identification contract')


def register_stage1_r14_safe_task(physical, iterations=ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    base, _ = stage1_v2_configs(physical, delay_curriculum=False)
    cfg, ppo = stage1_r14_safe_configs(physical, iterations)
    assert_stage1_r14_safe_deltas(base, cfg, ppo, iterations)
    register_policy_class()
    task_registry.register(TASK, F1Stage1R14SafeEnv, cfg, ppo)
    return task_registry
