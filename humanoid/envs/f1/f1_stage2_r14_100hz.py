"""F1 100 Hz parallel Stage 2 tracks from Jacobian-PASS parents r14_6000 and r18_7500.

Both tracks run natively at r14/r18-validated [5,40]/[0,40] ms + 7 ms ankle delivery LPF,
short stand [2,3] s (Q3 v5_copy), unclamped q_des, dual all-mode measured-pose ankle
constraints (-0.38/-1.0 and motor_margin 0.35/-1.0), level-foot SWING_JOINT_DELTA, and
lateral_swing_direction=0.0 + gentle lateral velocity progress bonus (0.6).
"""

from math import isclose

from humanoid.f1_stage2_r14_spec import (
    ACTION_DELAY_MS,
    DELIVERY_TAU_S,
    FEEDBACK_DELAY_MS,
    GAIT_TIME_RANGE,
    PROFILE,
    R18_SAFE_EXPERIMENT_NAME,
    R18_SAFE_GOAL_REVISION,
    R18_SAFE_ITERATIONS,
    R18_SAFE_NOMINAL_ONLY,
    R18_SAFE_PARENT_CUMULATIVE,
    R18_SAFE_PARENT_ITERATION,
    R18_SAFE_RECIPE,
    R18_SAFE_YAW_HOLD,
    STAGE2_R14_EXPERIMENT_NAME,
    STAGE2_R14_GOAL_REVISION,
    STAGE2_R14_ITERATIONS,
    STAGE2_R14_NOMINAL_ONLY,
    STAGE2_R14_PARENT_ITERATION,
    STAGE2_R14_RECIPE,
    STAGE2_R14_YAW_HOLD,
    TASK,
)
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_stage1_v2_100hz import _leaves
from .f1_stage2_v2_100hz import F1Stage2V2Cfg, stage2_v2_configs
from .f1_stage2_v3_100hz import F1Stage2V3Env


class F1Stage2R14Cfg(F1Stage2V2Cfg):
    """Track 1: r14_6000 -> Stage 2 (full DR, yaw_hold=True, short stand [2,3], [5,40]+7ms)."""

    class env(F1Stage2V2Cfg.env):
        goal_revision = STAGE2_R14_GOAL_REVISION
        recipe = STAGE2_R14_RECIPE
        nominal_identification = STAGE2_R14_NOMINAL_ONLY

    class commands(F1Stage2V2Cfg.commands):
        yaw_hold = STAGE2_R14_YAW_HOLD
        gait_time_range = {name: list(bounds) for name, bounds in GAIT_TIME_RANGE.items()}

    class domain_rand(F1Stage2V2Cfg.domain_rand):
        delivery_tau_d = DELIVERY_TAU_S
        lag_timesteps_range = list(ACTION_DELAY_MS)
        dof_lag_timesteps_range = list(FEEDBACK_DELAY_MS)


class F1R18AnkleSafeCfg(F1Stage2V2Cfg):
    """Track 2: r18_7500 -> ankle-safe minimal-delta continuation (nominal physics, yaw_hold=False)."""

    class env(F1Stage2V2Cfg.env):
        goal_revision = R18_SAFE_GOAL_REVISION
        recipe = R18_SAFE_RECIPE
        nominal_identification = R18_SAFE_NOMINAL_ONLY

    class commands(F1Stage2V2Cfg.commands):
        yaw_hold = R18_SAFE_YAW_HOLD
        gait_time_range = {name: list(bounds) for name, bounds in GAIT_TIME_RANGE.items()}

    class domain_rand(F1Stage2V2Cfg.domain_rand):
        delivery_tau_d = DELIVERY_TAU_S
        lag_timesteps_range = list(ACTION_DELAY_MS)
        dof_lag_timesteps_range = list(FEEDBACK_DELAY_MS)


class F1Stage2R14Env(F1Stage2V3Env):
    """Shared env for Track 1 & Track 2: enforces 7 ms ankle delivery LPF after apply_identification."""
    pass


def _build_r14_family_configs(
    physical,
    cfg_cls,
    recipe,
    experiment_name,
    iterations,
    init_tag,
    parent_iteration,
    parent_cumulative,
):
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    iterations = int(iterations)
    if iterations <= 0:
        raise ValueError('iterations must be positive')
    v2_cfg, ppo = stage2_v2_configs(physical, iterations=iterations)
    cfg = cfg_cls()
    cfg.asset.file = v2_cfg.asset.file
    cfg.control.stiffness = dict(v2_cfg.control.stiffness)
    cfg.control.damping = dict(v2_cfg.control.damping)
    cfg.env.num_envs = v2_cfg.env.num_envs

    dr = cfg.domain_rand
    dr.add_lag = True
    dr.randomize_lag_timesteps = True
    dr.randomize_lag_timesteps_perstep = False
    dr.lag_timesteps_range = list(ACTION_DELAY_MS)
    dr.add_dof_lag = True
    dr.randomize_dof_lag_timesteps = True
    dr.randomize_dof_lag_timesteps_perstep = False
    dr.dof_lag_timesteps_range = list(FEEDBACK_DELAY_MS)
    dr.enable_delivery = True
    dr.delivery_tau_d = float(DELIVERY_TAU_S)

    ppo.runner.max_iterations = iterations
    ppo.runner.experiment_name = experiment_name

    extra = dict(v2_cfg.env.checkpoint_extra)
    extra.update({
        'recipe': recipe,
        'init': init_tag,
        'parent_iteration': int(parent_iteration),
        'parent_cumulative_iterations': int(parent_cumulative),
        'cumulative_updates': int(parent_cumulative) + iterations,
        'nominal_identification': bool(cfg.env.nominal_identification),
        'yaw_hold': {
            'enabled': bool(cfg.commands.yaw_hold),
            'gain': cfg.commands.yaw_hold_gain,
            'clip': cfg.commands.yaw_hold_clip,
            'turn_threshold': cfg.commands.yaw_hold_turn_threshold,
            'raw_yaw_stand_gate': True,
        },
        'gait_time_range': {k: list(v) for k, v in cfg.commands.gait_time_range.items()},
        'delivery_tau_s_override': float(DELIVERY_TAU_S),
        'final_delay_action_ms': list(ACTION_DELAY_MS),
        'final_delay_feedback_ms': list(FEEDBACK_DELAY_MS),
        'delay_curriculum': False,
        'budget_updates': iterations,
    })
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def stage2_r14_configs(physical, iterations=STAGE2_R14_ITERATIONS):
    return _build_r14_family_configs(
        physical,
        cfg_cls=F1Stage2R14Cfg,
        recipe=STAGE2_R14_RECIPE,
        experiment_name=STAGE2_R14_EXPERIMENT_NAME,
        iterations=iterations,
        init_tag='warm_start_r14_6000',
        parent_iteration=STAGE2_R14_PARENT_ITERATION,
        parent_cumulative=STAGE2_R14_PARENT_ITERATION,
    )


def r18_ankle_safe_configs(physical, iterations=R18_SAFE_ITERATIONS):
    return _build_r14_family_configs(
        physical,
        cfg_cls=F1R18AnkleSafeCfg,
        recipe=R18_SAFE_RECIPE,
        experiment_name=R18_SAFE_EXPERIMENT_NAME,
        iterations=iterations,
        init_tag='warm_start_r18_7500',
        parent_iteration=R18_SAFE_PARENT_ITERATION,
        parent_cumulative=R18_SAFE_PARENT_CUMULATIVE,
    )


def assert_stage2_r14_deltas(v2_cfg, cfg, ppo, expected_iterations=STAGE2_R14_ITERATIONS):
    base, cur = {}, {}
    _leaves(v2_cfg, '', base)
    _leaves(cfg, '', cur)
    diff = {k for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
    declared = {
        'env.goal_revision',
        'env.recipe',
        'env.checkpoint_extra',
        'env.nominal_identification',
        'domain_rand.enable_delivery',
        'domain_rand.delivery_tau_d',
        'domain_rand.lag_timesteps_range',
        'domain_rand.dof_lag_timesteps_range',
    }
    optional = {'env.nominal_identification', 'domain_rand.enable_delivery'}
    unexpected = (diff - declared) | ((declared - optional) - diff)
    if unexpected:
        raise ValueError(f'Unexpected stage2_r14 config delta: {sorted(unexpected)}')
    if cfg.env.nominal_identification:
        raise ValueError('stage2_r14 must run with full identification DR (nominal_identification=False)')
    if not cfg.commands.yaw_hold or cfg.commands.heading_command:
        raise ValueError('stage2_r14 requires heading=False and yaw_hold=True')
    if cfg.commands.gait_time_range['stand'] != [2, 3]:
        raise ValueError('stage2_r14 must keep short stand [2, 3] s')
    if not isclose(cfg.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9):
        raise ValueError('stage2_r14 delivery_tau_d must be 0.007 s')
    if list(cfg.domain_rand.lag_timesteps_range) != list(ACTION_DELAY_MS):
        raise ValueError('stage2_r14 action delay must be [5, 40] ms')
    if list(cfg.domain_rand.dof_lag_timesteps_range) != list(FEEDBACK_DELAY_MS):
        raise ValueError('stage2_r14 feedback delay must be [0, 40] ms')
    if ppo.runner.experiment_name != STAGE2_R14_EXPERIMENT_NAME or ppo.runner.max_iterations != expected_iterations:
        raise ValueError('stage2_r14 runner experiment/budget mismatch')


def assert_r18_ankle_safe_deltas(v2_cfg, cfg, ppo, expected_iterations=R18_SAFE_ITERATIONS):
    base, cur = {}, {}
    _leaves(v2_cfg, '', base)
    _leaves(cfg, '', cur)
    diff = {k for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
    declared = {
        'env.goal_revision',
        'env.recipe',
        'env.checkpoint_extra',
        'env.nominal_identification',
        'commands.yaw_hold',
        'domain_rand.enable_delivery',
        'domain_rand.delivery_tau_d',
        'domain_rand.lag_timesteps_range',
        'domain_rand.dof_lag_timesteps_range',
    }
    optional = {'domain_rand.enable_delivery'}
    unexpected = (diff - declared) | ((declared - optional) - diff)
    if unexpected:
        raise ValueError(f'Unexpected r18_ankle_safe config delta: {sorted(unexpected)}')
    if not cfg.env.nominal_identification:
        raise ValueError('r18_ankle_safe must keep nominal_identification=True (no heavy knee DR jump)')
    if cfg.commands.yaw_hold or cfg.commands.heading_command:
        raise ValueError('r18_ankle_safe requires heading=False and yaw_hold=False (matching r18)')
    if cfg.commands.gait_time_range['stand'] != [2, 3]:
        raise ValueError('r18_ankle_safe must keep short stand [2, 3] s')
    if not isclose(cfg.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9):
        raise ValueError('r18_ankle_safe delivery_tau_d must be 0.007 s')
    if list(cfg.domain_rand.lag_timesteps_range) != list(ACTION_DELAY_MS):
        raise ValueError('r18_ankle_safe action delay must be [5, 40] ms')
    if list(cfg.domain_rand.dof_lag_timesteps_range) != list(FEEDBACK_DELAY_MS):
        raise ValueError('r18_ankle_safe feedback delay must be [0, 40] ms')
    if ppo.runner.experiment_name != R18_SAFE_EXPERIMENT_NAME or ppo.runner.max_iterations != expected_iterations:
        raise ValueError('r18_ankle_safe runner experiment/budget mismatch')


def register_stage2_r14_task(physical, iterations=STAGE2_R14_ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    v2_cfg, _ = stage2_v2_configs(physical, iterations=iterations)
    cfg, ppo = stage2_r14_configs(physical, iterations=iterations)
    assert_stage2_r14_deltas(v2_cfg, cfg, ppo, expected_iterations=iterations)
    register_policy_class()
    task_registry.register(TASK, F1Stage2R14Env, cfg, ppo)
    return task_registry


def register_r18_ankle_safe_task(physical, iterations=R18_SAFE_ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    v2_cfg, _ = stage2_v2_configs(physical, iterations=iterations)
    cfg, ppo = r18_ankle_safe_configs(physical, iterations=iterations)
    assert_r18_ankle_safe_deltas(v2_cfg, cfg, ppo, expected_iterations=iterations)
    register_policy_class()
    task_registry.register(TASK, F1Stage2R14Env, cfg, ppo)
    return task_registry
