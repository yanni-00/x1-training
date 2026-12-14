"""Exact GM Stage 2 config with action/feedback upper bounds reduced to25ms."""

from humanoid.f1_stage2_from_t218_lag25_spec import (
    ACTION_DELAY_MS, EXPERIMENT_NAME, FEEDBACK_DELAY_MS, GOAL_REVISION, RECIPE, TASK,
)
from .f1_stage1_v2_100hz import _leaves
from .f1_stage2_from_t218_100hz import (
    F1Stage2FromT218Env, assert_stage2_from_t218_values, stage2_from_t218_configs,
)


class F1Stage2FromT218Lag25Env(F1Stage2FromT218Env):
    pass


def stage2_from_t218_lag25_configs(physical):
    cfg, ppo = stage2_from_t218_configs(physical)
    cfg.env.recipe = RECIPE
    cfg.env.goal_revision = GOAL_REVISION
    cfg.domain_rand.lag_timesteps_range = list(ACTION_DELAY_MS)
    cfg.domain_rand.dof_lag_timesteps_range = list(FEEDBACK_DELAY_MS)
    ppo.runner.experiment_name = EXPERIMENT_NAME
    cfg.env.checkpoint_extra = dict(cfg.env.checkpoint_extra, recipe=RECIPE,
        comparison_recipe='stage2_from_t218_100hz',
        comparison_variable='action_and_feedback_delay_upper_bound_30_to25_ms',
        final_delay_action_ms=list(ACTION_DELAY_MS), final_delay_feedback_ms=list(FEEDBACK_DELAY_MS))
    return cfg, ppo


def assert_lag25_values(cfg, ppo):
    assert_stage2_from_t218_values(cfg, ppo, recipe=RECIPE, goal_revision=GOAL_REVISION,
                                   experiment_name=EXPERIMENT_NAME, action_delay_ms=ACTION_DELAY_MS,
                                   feedback_delay_ms=FEEDBACK_DELAY_MS)


def assert_lag25_deltas(physical, cfg, ppo):
    base, base_ppo = stage2_from_t218_configs(physical)
    a, b = {}, {}
    _leaves(base, '', a)
    _leaves(cfg, '', b)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    expected = {'env.recipe', 'env.goal_revision', 'env.checkpoint_extra',
                'domain_rand.lag_timesteps_range', 'domain_rand.dof_lag_timesteps_range'}
    if diff != expected:
        raise ValueError('Lag25 comparison contains an extra config change: ' + str(sorted(diff ^ expected)))
    a, b = {}, {}
    _leaves(base_ppo, '', a)
    _leaves(ppo, '', b)
    if {k for k in set(a) | set(b) if a.get(k) != b.get(k)} != {'runner.experiment_name'}:
        raise ValueError('Lag25 must retain the exact GM PPO/seed/budget configuration')
    assert_lag25_values(cfg, ppo)
    return sorted(diff)


def register_stage2_from_t218_lag25_task(physical):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    cfg, ppo = stage2_from_t218_lag25_configs(physical)
    assert_lag25_deltas(physical, cfg, ppo)
    register_policy_class()
    task_registry.register(TASK, F1Stage2FromT218Lag25Env, cfg, ppo)
    return task_registry
