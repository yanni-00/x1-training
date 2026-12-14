"""F1 100 Hz Stage 1 v3 robust-delay base environment and configuration (Route B).

Inherits F1Stage1V2Cfg / F1Stage1V2Env and changes ONLY the delay & ankle delivery LPF
parameters to match r14/r18 real-robot-validated phase margin ([5,40]/[0,40] ms + 7 ms LPF),
enforced after apply_identification() inside F1Stage1V3Env.__init__ so
parameter_identification.json remains untouched for earlier recipes.
"""

from math import isclose

from humanoid.f1_stage1_v3_spec import (
    DELAY_SEGMENTS,
    DELIVERY_TAU_S,
    EXPERIMENT_NAME,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    GOAL_REVISION,
    ITERATIONS,
    PARENT_ITERATION,
    PROFILE,
    RECIPE,
    TASK,
)
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_stage1_v2_100hz import (
    F1Stage1V2Cfg,
    F1Stage1V2Env,
    _leaves,
    stage1_v2_configs,
)


class F1Stage1V3Cfg(F1Stage1V2Cfg):
    class env(F1Stage1V2Cfg.env):
        goal_revision = GOAL_REVISION
        recipe = RECIPE

    class domain_rand(F1Stage1V2Cfg.domain_rand):
        delivery_tau_d = DELIVERY_TAU_S
        lag_timesteps_range = list(FINAL_ACTION_DELAY_MS)
        dof_lag_timesteps_range = list(FINAL_FEEDBACK_DELAY_MS)


class F1Stage1V3Env(F1Stage1V2Env):
    """Stage 1 v3 env: enforces 7 ms ankle delivery LPF after apply_identification()."""

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.cfg.domain_rand.enable_delivery = True
        self.cfg.domain_rand.delivery_tau_d = float(DELIVERY_TAU_S)


def stage1_v3_configs(physical, delay_curriculum=True, iterations=ITERATIONS):
    """Build Stage 1 v3 env/PPO configs with r14/r18 [5,40]/[0,40] ms + 7 ms LPF."""
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    iterations = int(iterations)
    if iterations <= 0:
        raise ValueError('iterations must be positive')
    v2_cfg, ppo = stage1_v2_configs(
        physical,
        delay_curriculum=delay_curriculum,
        init_mode='warm_start_r11',
        segment_iterations=max(1, iterations // len(DELAY_SEGMENTS)),
    )
    cfg = F1Stage1V3Cfg()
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
    ppo.runner.experiment_name = EXPERIMENT_NAME

    extra = dict(v2_cfg.env.checkpoint_extra)
    extra.update({
        'recipe': RECIPE,
        'init': 'warm_start_r11',
        'parent_iteration': PARENT_ITERATION,
        'cumulative_updates': PARENT_ITERATION + iterations,
        'delivery_tau_s_override': float(DELIVERY_TAU_S),
        'final_delay_action_ms': list(FINAL_ACTION_DELAY_MS),
        'final_delay_feedback_ms': list(FINAL_FEEDBACK_DELAY_MS),
        'delay_curriculum': bool(delay_curriculum),
        'delay_segments': [dict(s) for s in DELAY_SEGMENTS] if delay_curriculum else None,
        'budget_updates': iterations,
    })
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def assert_stage1_v3_deltas(v2_cfg, v3_cfg, v3_ppo, expected_iterations=ITERATIONS):
    """Machine gate: Stage 1 v3 may differ from Stage 1 v2 ONLY in delay/delivery/metadata leaves."""
    base, v3 = {}, {}
    _leaves(v2_cfg, '', base)
    _leaves(v3_cfg, '', v3)
    diff = {key for key in set(base) | set(v3) if base.get(key) != v3.get(key)}
    declared = {
        'env.goal_revision',
        'env.recipe',
        'env.checkpoint_extra',
        'domain_rand.enable_delivery',
        'domain_rand.delivery_tau_d',
        'domain_rand.lag_timesteps_range',
        'domain_rand.dof_lag_timesteps_range',
    }
    unexpected = (diff - declared) | ((declared - {'domain_rand.enable_delivery'}) - diff)
    if unexpected:
        raise ValueError(f'Unexpected Stage 1 v3 config delta: {sorted(unexpected)}')
    if not isclose(v3_cfg.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9):
        raise ValueError('Stage 1 v3 delivery_tau_d must be 0.007 s')
    if list(v3_cfg.domain_rand.lag_timesteps_range) != list(FINAL_ACTION_DELAY_MS):
        raise ValueError('Stage 1 v3 action delay must end at [5, 40] ms')
    if list(v3_cfg.domain_rand.dof_lag_timesteps_range) != list(FINAL_FEEDBACK_DELAY_MS):
        raise ValueError('Stage 1 v3 feedback delay must end at [0, 40] ms')
    if not v3_cfg.commands.heading_command or v3_cfg.commands.yaw_hold:
        raise ValueError('Stage 1 v3 must keep heading_command=True, yaw_hold=False')
    if list(v3_cfg.commands.ranges.lin_vel_x) != [-0.4, 1.2]:
        raise ValueError('Stage 1 v3 must keep Stage 1 lin_vel_x=[-0.4, 1.2]')
    if v3_cfg.env.ankle_limit_enabled:
        raise ValueError('Stage 1 v3 must NOT clamp policy q_des')
    if v3_cfg.rewards.scales.lateral_swing_direction != 0.0:
        raise ValueError('Stage 1 v3 must keep lateral_swing_direction=0.0')
    if v3_ppo.runner.experiment_name != EXPERIMENT_NAME:
        raise ValueError('Stage 1 v3 must write to its own experiment directory')
    if v3_ppo.runner.max_iterations != expected_iterations:
        raise ValueError('Stage 1 v3 budget mismatch')


def register_stage1_v3_task(physical, delay_curriculum=True, iterations=ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    v2_cfg, _ = stage1_v2_configs(
        physical,
        delay_curriculum=delay_curriculum,
        init_mode='warm_start_r11',
        segment_iterations=max(1, iterations // len(DELAY_SEGMENTS)),
    )
    cfg, ppo = stage1_v3_configs(physical, delay_curriculum=delay_curriculum, iterations=iterations)
    assert_stage1_v3_deltas(v2_cfg, cfg, ppo, expected_iterations=iterations)
    register_policy_class()
    task_registry.register(TASK, F1Stage1V3Env, cfg, ppo)
    return task_registry
