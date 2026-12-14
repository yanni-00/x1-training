"""r19: R18 (cumulative 7500) +1000 with the low-speed lateral swing scaled.

Owner 2026-12-07 plan: the dense lateral swing-direction bonus (weight 60 at
v_ref=0.4 m/s) is the only change. Its per-step reward is multiplied by
``min(|vy_cmd| / 0.4, 1)``, so the test band's effective weight is 15 at
0.10 m/s and 30 at 0.20 m/s while 0.40 m/s stays at 60. Everything else is the
r18 low-lift recipe: cycle_time 0.7 s, clearance window 0.02/0.04 m, r14 swing
reference, raw ankle target into PD (no limiter), heading off/direct wz,
lin_vel_x uniform [0.1,0.4], r14 delays and ankle torque LPF.
"""
from math import isclose

from humanoid.f1_contract import nonnegative
from .f1_identified_forward_progress_100hz import (
    PROFILE,
    delay_range,
    identified_configs,
)
from .f1_lowlift_recipe_100hz import (
    EXPERIMENT_NAME as RECIPE_EXPERIMENT_NAME,
    FORWARD_VX_RANGE,
    ITERATIONS as RECIPE_ITERATIONS,
    F1LowLiftRecipe100HzCfg,
    F1LowLiftRecipe100HzEnv,
    RECIPE as RECIPE_NAME,
    recipe_configs,
)
from .f1_target_speed_ramp_100hz import F1TargetSpeedRamp100HzCfgPPO

RECIPE = 'lowlift_lateral_scale_100hz'
EXPERIMENT_NAME = 'f1_walk_stage2_100hz_low_lift_lateral_scale'
ITERATIONS = 1000
LATERAL_SCALE_V_REF = 0.4
PARENT_ITERATION = 1500          # r18 model_1500; cumulative 6000 + 1500 = 7500
LATERAL_SCALE = {
    'rule': 'lateral_swing_direction * min(|vy_cmd| / 0.4, 1)',
    'v_ref_mps': LATERAL_SCALE_V_REF,
    'base_weight': 60.0,
    'effective_weights': {'0.10': 15.0, '0.20': 30.0, '0.40': 60.0},
}


class F1LowLiftLateralScale100HzCfg(F1LowLiftRecipe100HzCfg):
    class env(F1LowLiftRecipe100HzCfg.env):
        recipe = RECIPE
        lateral_swing_scale = True
        lateral_swing_scale_ref = LATERAL_SCALE_V_REF


class F1LowLiftLateralScale100HzEnv(F1LowLiftRecipe100HzEnv):
    def _reward_lateral_swing_direction(self):
        base = super()._reward_lateral_swing_direction()
        ref = float(getattr(self.cfg.env, 'lateral_swing_scale_ref', LATERAL_SCALE_V_REF))
        scale = (self.commands[:, 1].abs() / ref).clamp(max=1.0)
        return base * scale


def lateral_scale_configs(physical):
    return recipe_configs(
        physical,
        cfg_cls=F1LowLiftLateralScale100HzCfg,
        experiment_name=EXPERIMENT_NAME,
        iterations=ITERATIONS,
        extra_recipe={
            'lateral_swing_scale': LATERAL_SCALE,
            'parent_iteration': PARENT_ITERATION,
            'cumulative_updates': 6000 + PARENT_ITERATION + ITERATIONS,
        })


def assert_lateral_scale_deltas(recipe_cfg, scale_cfg, scale_ppo, recipe_ppo):
    from .f1_stage2_ankle_limit_100hz import _leaves
    base, stage = {}, {}
    _leaves(recipe_cfg, '', base)
    _leaves(scale_cfg, '', stage)
    diff = {key for key in set(base) | set(stage) if base.get(key) != stage.get(key)}
    declared = {'env.recipe', 'env.lateral_swing_scale', 'env.lateral_swing_scale_ref',
                'env.checkpoint_extra'}
    undeclared = diff - declared
    if undeclared:
        raise ValueError('Undeclared lateral-scale deltas: ' + ', '.join(sorted(undeclared)))
    missing = declared - diff
    if missing:
        raise ValueError('Declared lateral-scale deltas did not take effect: '
                         + ', '.join(sorted(missing)))
    if scale_ppo.runner.max_iterations != ITERATIONS:
        raise ValueError('Lateral-scale budget must stay at 1000 updates')
    if scale_ppo.runner.experiment_name != EXPERIMENT_NAME:
        raise ValueError('Unexpected lateral-scale experiment name')
    a, b = {}, {}
    _leaves(recipe_ppo, '', a)
    _leaves(scale_ppo, '', b)
    ppo_diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    allowed = {'runner.experiment_name', 'runner.max_iterations'}
    if ppo_diff - allowed or allowed - ppo_diff:
        raise ValueError('Unexpected lateral-scale PPO deltas: ' + ', '.join(sorted(ppo_diff)))
    return diff


def register_lateral_scale_task(physical):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    from .f1_lowlift_recipe_100hz import TASK

    cfg, ppo = lateral_scale_configs(physical)
    recipe_cfg, recipe_ppo = recipe_configs(physical)
    assert_lateral_scale_deltas(recipe_cfg, cfg, ppo, recipe_ppo)
    if not getattr(cfg.env, 'lateral_swing_scale', False):
        raise ValueError('Lateral-scale recipe flag missing')
    if cfg.commands.heading_command or cfg.commands.yaw_hold:
        raise ValueError('Lateral-scale recipe requires direct wz commands')
    if list(cfg.commands.ranges.lin_vel_x) != FORWARD_VX_RANGE:
        raise ValueError('Forward sampling must stay at [0.1, 0.4] m/s')
    register_policy_class()
    task_registry.register(TASK, F1LowLiftLateralScale100HzEnv, cfg, ppo)
    return task_registry