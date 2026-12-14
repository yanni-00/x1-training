"""F1 100 Hz Stage 2 v3 robust-delay continuation environment and configuration.

Inherits F1Stage2V2Cfg / F1Stage2V2Env and changes ONLY the phase-margin / stand-stability
parameters identified in 2026-12-10 real-robot forensics:
  * Ankle delivery LPF restored to r18-validated 7 ms (delivery_tau_d = 0.007 s),
    enforced after apply_identification() inside F1Stage2V3Env.__init__ so
    parameter_identification.json remains untouched for earlier recipes.
  * Delay ranges widened to r18-validated [5, 40] ms action / [0, 40] ms feedback
    (trained via 3-segment smooth ramp d1->d2->d3 = 500+500+1000 = 2000 updates).
  * gait_time_range['stand'] restored from [2, 3] s to [4, 5] s to suppress stand
    micro-oscillation.
"""

from math import isclose

from humanoid.f1_stage2_v3_spec import (
    DELAY_SEGMENTS,
    DELIVERY_TAU_S,
    EXPERIMENT_NAME,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    GAIT_TIME_RANGE,
    GOAL_REVISION,
    ITERATIONS,
    PARENT_CUMULATIVE_ITERATIONS,
    PARENT_ITERATION,
    PROFILE,
    RECIPE,
    ROUTE_B_EXPERIMENT_NAME,
    ROUTE_B_ITERATIONS,
    ROUTE_B_PARENT_CUMULATIVE_ITERATIONS,
    ROUTE_B_PARENT_ITERATION,
    TASK,
)
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_stage1_v2_100hz import _leaves
from .f1_stage2_v2_100hz import (
    F1Stage2V2Cfg,
    F1Stage2V2Env,
    stage2_v2_configs,
)


class F1Stage2V3Cfg(F1Stage2V2Cfg):
    class env(F1Stage2V2Cfg.env):
        goal_revision = GOAL_REVISION
        recipe = RECIPE

    class commands(F1Stage2V2Cfg.commands):
        gait_time_range = {name: list(bounds) for name, bounds in GAIT_TIME_RANGE.items()}

    class domain_rand(F1Stage2V2Cfg.domain_rand):
        delivery_tau_d = DELIVERY_TAU_S
        lag_timesteps_range = list(FINAL_ACTION_DELAY_MS)
        dof_lag_timesteps_range = list(FINAL_FEEDBACK_DELAY_MS)


class F1Stage2V3Env(F1Stage2V2Env):
    """Stage 2 v3 env: enforces 7 ms ankle delivery LPF after apply_identification()."""

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        # F1WalkingEnv.__init__ calls apply_identification(cfg), which sets delivery_tau_d
        # from parameter_identification.json (2 ms). Restore Stage 2 v3's 7 ms LPF here so
        # both training and replay always execute at 7 ms without altering earlier recipes.
        self.cfg.domain_rand.enable_delivery = True
        self.cfg.domain_rand.delivery_tau_d = float(DELIVERY_TAU_S)


def stage2_v3_configs(
    physical,
    delay_curriculum=True,
    iterations=ITERATIONS,
    experiment_name=EXPERIMENT_NAME,
    init_tag='warm_start_stage2_v2_11500',
    parent_iteration=PARENT_ITERATION,
    parent_cumulative_iterations=PARENT_CUMULATIVE_ITERATIONS,
):
    """Build Stage 2 v3 env/PPO configs with r18-validated [5,40]/[0,40] ms + 7 ms LPF."""
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    iterations = int(iterations)
    if iterations <= 0:
        raise ValueError('iterations must be positive')
    _, ppo = stage2_v2_configs(physical, iterations=iterations)
    cfg = F1Stage2V3Cfg()
    v2_cfg, _ = stage2_v2_configs(physical, iterations=iterations)

    # Copy validated identified asset/control/env settings from v2, then lock v3 timing.
    cfg.asset.file = v2_cfg.asset.file
    cfg.control.stiffness = dict(v2_cfg.control.stiffness)
    cfg.control.damping = dict(v2_cfg.control.damping)
    cfg.env.num_envs = v2_cfg.env.num_envs

    dr = cfg.domain_rand
    dr.add_lag = True
    dr.randomize_lag_timesteps = True
    dr.randomize_lag_timesteps_perstep = False
    dr.lag_timesteps_range = list(FINAL_ACTION_DELAY_MS)
    dr.add_dof_lag = True
    dr.randomize_dof_lag_timesteps = True
    dr.randomize_dof_lag_timesteps_perstep = False
    dr.dof_lag_timesteps_range = list(FINAL_FEEDBACK_DELAY_MS)
    dr.enable_delivery = True
    dr.delivery_tau_d = float(DELIVERY_TAU_S)

    ppo.runner.max_iterations = iterations
    ppo.runner.experiment_name = experiment_name

    extra = dict(v2_cfg.env.checkpoint_extra)
    extra.update({
        'recipe': RECIPE,
        'init': init_tag,
        'parent_iteration': int(parent_iteration),
        'parent_cumulative_iterations': int(parent_cumulative_iterations),
        'cumulative_updates': int(parent_cumulative_iterations) + iterations,
        'gait_time_range': {k: list(v) for k, v in cfg.commands.gait_time_range.items()},
        'delivery_tau_s_override': float(DELIVERY_TAU_S),
        'final_delay_action_ms': list(FINAL_ACTION_DELAY_MS),
        'final_delay_feedback_ms': list(FINAL_FEEDBACK_DELAY_MS),
        'delay_curriculum': bool(delay_curriculum),
        'delay_segments': [dict(s) for s in DELAY_SEGMENTS] if delay_curriculum else None,
        'budget_updates': iterations,
    })
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def assert_stage2_v3_deltas(
    v2_cfg,
    v3_cfg,
    v3_ppo,
    expected_iterations=ITERATIONS,
    expected_experiment_name=EXPERIMENT_NAME,
):
    """Machine gate: Stage 2 v3 may differ from Stage 2 v2 ONLY in phase-margin / stand leaves."""
    base, v3 = {}, {}
    _leaves(v2_cfg, '', base)
    _leaves(v3_cfg, '', v3)
    diff = {key for key in set(base) | set(v3) if base.get(key) != v3.get(key)}
    declared = {
        'env.goal_revision',
        'env.recipe',
        'env.checkpoint_extra',
        'commands.gait_time_range',
        'domain_rand.enable_delivery',
        'domain_rand.delivery_tau_d',
        'domain_rand.lag_timesteps_range',
        'domain_rand.dof_lag_timesteps_range',
    }
    # enable_delivery may already be True or False on un-applied cfg; allow subset on that one flag
    unexpected = (diff - declared) | ((declared - {'domain_rand.enable_delivery'}) - diff)
    if unexpected:
        raise ValueError(f'Unexpected Stage 2 v3 config delta: {sorted(unexpected)}')
    if not isclose(v3_cfg.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9):
        raise ValueError('Stage 2 v3 delivery_tau_d must be 0.007 s')
    if list(v3_cfg.domain_rand.lag_timesteps_range) != list(FINAL_ACTION_DELAY_MS):
        raise ValueError('Stage 2 v3 action delay must end at [5, 40] ms')
    if list(v3_cfg.domain_rand.dof_lag_timesteps_range) != list(FINAL_FEEDBACK_DELAY_MS):
        raise ValueError('Stage 2 v3 feedback delay must end at [0, 40] ms')
    if v3_cfg.commands.gait_time_range['stand'] != [4, 5]:
        raise ValueError('Stage 2 v3 stand duration must be [4, 5] s')
    if v3_cfg.env.ankle_limit_enabled:
        raise ValueError('Stage 2 v3 must NOT clamp policy q_des')
    if v3_cfg.rewards.scales.lateral_swing_direction != 0.0:
        raise ValueError('Stage 2 v3 must keep lateral_swing_direction=0.0')
    if v3_ppo.runner.experiment_name != expected_experiment_name:
        raise ValueError('Stage 2 v3 must write to its own experiment directory')
    if v3_ppo.runner.max_iterations != expected_iterations:
        raise ValueError('Stage 2 v3 budget mismatch')


def register_stage2_v3_task(physical, delay_curriculum=True, iterations=ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    v2_cfg, _ = stage2_v2_configs(physical, iterations=iterations)
    cfg, ppo = stage2_v3_configs(physical, delay_curriculum=delay_curriculum, iterations=iterations)
    assert_stage2_v3_deltas(v2_cfg, cfg, ppo, expected_iterations=iterations)
    register_policy_class()
    task_registry.register(TASK, F1Stage2V3Env, cfg, ppo)
    return task_registry


def stage2_v3_route_b_configs(physical, iterations=ROUTE_B_ITERATIONS):
    """Build Route B Stage 2 configs: direct full [5,40]/[0,40] ms + 7 ms from Stage 1 v3 9000."""
    return stage2_v3_configs(
        physical,
        delay_curriculum=False,
        iterations=iterations,
        experiment_name=ROUTE_B_EXPERIMENT_NAME,
        init_tag='warm_start_stage1_v3_9000',
        parent_iteration=ROUTE_B_PARENT_ITERATION,
        parent_cumulative_iterations=ROUTE_B_PARENT_CUMULATIVE_ITERATIONS,
    )


def register_stage2_v3_route_b_task(physical, iterations=ROUTE_B_ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    v2_cfg, _ = stage2_v2_configs(physical, iterations=iterations)
    cfg, ppo = stage2_v3_route_b_configs(physical, iterations=iterations)
    assert_stage2_v3_deltas(
        v2_cfg,
        cfg,
        ppo,
        expected_iterations=iterations,
        expected_experiment_name=ROUTE_B_EXPERIMENT_NAME,
    )
    register_policy_class()
    task_registry.register(TASK, F1Stage2V3Env, cfg, ppo)
    return task_registry
