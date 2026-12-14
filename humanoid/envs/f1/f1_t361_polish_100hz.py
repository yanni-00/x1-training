"""Preserve T361 dynamics and ankle behavior, vary only reward weights."""
from .f1_stage2_from_t218_100hz import stage2_from_t218_configs, assert_stage2_from_t218_deltas
from .f1_r14_hedge_100hz import F1Stage2R14NominalMildEnv
from .f1_stage1_v2_100hz import _leaves
from humanoid.f1_t361_polish_spec import ITERATIONS, PARENT_SHA256


def polish_configs(physical, group):
    if group not in ('A', 'B'):
        raise ValueError('Unknown polish group')
    cfg, ppo = stage2_from_t218_configs(physical)
    assert_stage2_from_t218_deltas(physical, cfg, ppo)
    before = {}
    _leaves(cfg, '', before)
    cfg.rewards.scales.vel_mismatch_exp = 1.5
    cfg.rewards.scales.orientation = 1.0 if group == 'A' else 2.0
    cfg.env.recipe = 'stage2_t361_polish_' + group.lower() + '_100hz'
    cfg.env.goal_revision = 'F1-WALK-100HZ-t361-polish-' + group
    extra = dict(cfg.env.checkpoint_extra)
    extra.update(recipe=cfg.env.recipe, init='weights_only_warm_start_t361_2000',
                 parent_iteration=2000, parent_cumulative_iterations=9500,
                 parent_sha256=PARENT_SHA256, parent_source_task_id='TASK_20261211_361',
                 cumulative_updates=11000, budget_updates=ITERATIONS, polish_group=group,
                 reference_recipe='stage2_from_t218_100hz',
                 reward_override={'orientation': cfg.rewards.scales.orientation,
                                  'vel_mismatch_exp': 1.5, 'feet_clearance': 1.0})
    cfg.env.checkpoint_extra = extra
    ppo.runner.max_iterations = ITERATIONS
    ppo.runner.experiment_name = 'f1_walk_' + cfg.env.recipe
    after = {}
    _leaves(cfg, '', after)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    allowed = {'rewards.scales.vel_mismatch_exp', 'env.recipe', 'env.goal_revision', 'env.checkpoint_extra'}
    if group == 'B':
        allowed.add('rewards.scales.orientation')
    if changed != allowed:
        raise ValueError('Unexpected T361 training delta: ' + str(changed ^ allowed))
    assert cfg.rewards.scales.feet_clearance == 1.0
    return cfg, ppo


def register_polish_task(physical, group):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    cfg, ppo = polish_configs(physical, group)
    register_policy_class()
    task_registry.register('f1_walk_stage2', F1Stage2R14NominalMildEnv, cfg, ppo)
    return task_registry
