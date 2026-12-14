"""T361 Plan A continuation: steady pure-forward stride consistency + vx smoothness.

Inherits F1Stage2FromT218Env and changes ONLY two strictly steady-pure-forward-gated
rewards (zero effect on stand, startup, lateral, turning, delay, LPF, physics,
orientation, vel_mismatch_exp, or measured ankle posture rewards).
"""

from math import isclose

from humanoid.f1_t361_stride_consist_spec import (
    EXPERIMENT_NAME,
    FORWARD_VEL_EMA_TAU_S,
    FORWARD_VEL_SMOOTH_MAX_RAW,
    FORWARD_VEL_SMOOTH_TOL_MPS,
    FORWARD_VEL_SMOOTH_WEIGHT,
    GOAL_REVISION,
    ITERATIONS,
    PARENT_CUMULATIVE_ITERATIONS,
    PARENT_ITERATION,
    PARENT_SHA256,
    PARENT_SOURCE_TASK_ID,
    RECIPE,
    STEADY_PENALTY_MIN_S,
    STEADY_SEED_MIN_S,
    STRIDE_CONSISTENCY_WEIGHT,
    STRIDE_MAX_RAW,
    STRIDE_TOL_M,
    TASK,
    init_stride_consist_state,
    reset_stride_consist_state,
    update_stride_consist_state,
)
from .f1_stage1_v2_100hz import _leaves
from .f1_stage2_from_t218_100hz import (
    F1Stage2FromT218Env,
    assert_stage2_from_t218_deltas,
    stage2_from_t218_configs,
)


class F1T361StrideConsistEnv(F1Stage2FromT218Env):
    """T361 Stage 2 env + steady pure-forward touchdown stride consistency & vx smoothness."""

    def _init_buffers(self):
        super()._init_buffers()
        self._stride_consist_state = init_stride_consist_state(self.num_envs, self.device)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        reset_stride_consist_state(
            self._stride_consist_state, env_ids, self.base_lin_vel[:, 0]
        )

    def _post_refresh_step_hook(self):
        parent_hook = getattr(super(), '_post_refresh_step_hook', None)
        if parent_hook is not None:
            parent_hook()
        update_stride_consist_state(
            self._stride_consist_state,
            dt=self.dt,
            commands=self.commands,
            raw_yaw_cmd=self.raw_yaw_cmd,
            yaw_hold=bool(self.cfg.commands.yaw_hold),
            base_quat=self.base_quat,
            base_lin_vel=self.base_lin_vel,
            feet_pos_xy=self.rigid_state[:, self.feet_indices, :2],
            feet_contact_fz=self.contact_forces[:, self.feet_indices, 2],
            stride_tol_m=float(getattr(self.cfg.rewards, 'stride_consistency_tol_m', STRIDE_TOL_M)),
            stride_max_raw=float(getattr(self.cfg.rewards, 'stride_consistency_max_raw', STRIDE_MAX_RAW)),
            vx_smooth_tol=float(getattr(self.cfg.rewards, 'forward_vel_smooth_tol_mps', FORWARD_VEL_SMOOTH_TOL_MPS)),
            vx_smooth_max_raw=float(getattr(self.cfg.rewards, 'forward_vel_smooth_max_raw', FORWARD_VEL_SMOOTH_MAX_RAW)),
            vx_ema_tau_s=float(getattr(self.cfg.rewards, 'forward_vel_ema_tau_s', FORWARD_VEL_EMA_TAU_S)),
            seed_min_s=float(getattr(self.cfg.rewards, 'stride_consistency_seed_min_s', STEADY_SEED_MIN_S)),
            penalty_min_s=float(getattr(self.cfg.rewards, 'stride_consistency_penalty_min_s', STEADY_PENALTY_MIN_S)),
        )

    def _reward_stride_consistency(self):
        """Positive squared mismatch held from latest steady-forward touchdown; scale is negative."""
        return self._stride_consist_state['held_err']

    def _reward_forward_vel_smooth(self):
        """Positive squared vx deviation from 1-cycle EMA during steady forward; scale is negative."""
        return self._stride_consist_state['vx_smooth_err']


def t361_stride_consist_configs(physical):
    cfg, ppo = stage2_from_t218_configs(physical)
    assert_stage2_from_t218_deltas(physical, cfg, ppo)

    cfg.env.recipe = RECIPE
    cfg.env.goal_revision = GOAL_REVISION
    cfg.rewards.stride_consistency_tol_m = STRIDE_TOL_M
    cfg.rewards.stride_consistency_max_raw = STRIDE_MAX_RAW
    cfg.rewards.stride_consistency_seed_min_s = STEADY_SEED_MIN_S
    cfg.rewards.stride_consistency_penalty_min_s = STEADY_PENALTY_MIN_S
    cfg.rewards.forward_vel_smooth_tol_mps = FORWARD_VEL_SMOOTH_TOL_MPS
    cfg.rewards.forward_vel_smooth_max_raw = FORWARD_VEL_SMOOTH_MAX_RAW
    cfg.rewards.forward_vel_ema_tau_s = FORWARD_VEL_EMA_TAU_S
    cfg.rewards.scales.stride_consistency = STRIDE_CONSISTENCY_WEIGHT
    cfg.rewards.scales.forward_vel_smooth = FORWARD_VEL_SMOOTH_WEIGHT

    ppo.runner.max_iterations = ITERATIONS
    ppo.runner.experiment_name = EXPERIMENT_NAME

    extra = dict(cfg.env.checkpoint_extra)
    extra.update({
        'recipe': RECIPE,
        'init': 'weights_only_warm_start_t361_2000',
        'reference_recipe': 'stage2_from_t218_100hz',
        'parent_iteration': PARENT_ITERATION,
        'parent_cumulative_iterations': PARENT_CUMULATIVE_ITERATIONS,
        'parent_sha256': PARENT_SHA256,
        'parent_source_task_id': PARENT_SOURCE_TASK_ID,
        'cumulative_updates': PARENT_CUMULATIVE_ITERATIONS + ITERATIONS,
        'budget_updates': ITERATIONS,
        'stride_consistency': {
            'weight': STRIDE_CONSISTENCY_WEIGHT,
            'tol_m': STRIDE_TOL_M,
            'max_raw': STRIDE_MAX_RAW,
            'seed_min_s': STEADY_SEED_MIN_S,
            'penalty_min_s': STEADY_PENALTY_MIN_S,
        },
        'forward_vel_smooth': {
            'weight': FORWARD_VEL_SMOOTH_WEIGHT,
            'tol_mps': FORWARD_VEL_SMOOTH_TOL_MPS,
            'max_raw': FORWARD_VEL_SMOOTH_MAX_RAW,
            'ema_tau_s': FORWARD_VEL_EMA_TAU_S,
        },
    })
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def assert_t361_stride_consist_deltas(physical, cfg, ppo):
    base, base_ppo = stage2_from_t218_configs(physical)
    a, b = {}, {}
    _leaves(base, '', a)
    _leaves(cfg, '', b)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    expected = {
        'env.recipe',
        'env.goal_revision',
        'env.checkpoint_extra',
        'rewards.stride_consistency_tol_m',
        'rewards.stride_consistency_max_raw',
        'rewards.stride_consistency_seed_min_s',
        'rewards.stride_consistency_penalty_min_s',
        'rewards.forward_vel_smooth_tol_mps',
        'rewards.forward_vel_smooth_max_raw',
        'rewards.forward_vel_ema_tau_s',
        'rewards.scales.stride_consistency',
        'rewards.scales.forward_vel_smooth',
    }
    if diff != expected:
        raise ValueError('T361 Plan A config delta differs: ' + str(sorted(diff ^ expected)))
    p, q = {}, {}
    _leaves(base_ppo, '', p)
    _leaves(ppo, '', q)
    if {k for k in set(p) | set(q) if p.get(k) != q.get(k)} != {'runner.experiment_name', 'runner.max_iterations'}:
        raise ValueError('Only budget and experiment directory may change in PPO')
    assert_t361_stride_consist_values(cfg, ppo)
    return sorted(diff)


def assert_t361_stride_consist_values(cfg, ppo):
    dr = cfg.domain_rand
    checks = [
        cfg.asset.name == TASK,
        cfg.env.recipe == RECIPE,
        cfg.env.goal_revision == GOAL_REVISION,
        cfg.env.nominal_identification is True,
        cfg.env.ankle_limit_enabled is False,
        not cfg.commands.heading_command and cfg.commands.yaw_hold,
        list(dr.lag_timesteps_range) == [5, 30],
        list(dr.dof_lag_timesteps_range) == [0, 30],
        dr.enable_delivery and isclose(dr.delivery_tau_d, 0.007),
        isclose(cfg.rewards.scales.orientation, 1.0),
        isclose(cfg.rewards.scales.vel_mismatch_exp, 0.5),
        isclose(cfg.rewards.scales.feet_clearance, 1.0),
        isclose(cfg.rewards.scales.ankle_pitch_soft_lower, -0.5),
        isclose(cfg.rewards.scales.ankle_motor_margin, -0.5),
        isclose(cfg.rewards.scales.stride_consistency, STRIDE_CONSISTENCY_WEIGHT),
        isclose(cfg.rewards.scales.forward_vel_smooth, FORWARD_VEL_SMOOTH_WEIGHT),
        ppo.runner.max_iterations == ITERATIONS,
        ppo.runner.experiment_name == EXPERIMENT_NAME,
        cfg.env.checkpoint_extra['parent_sha256'] == PARENT_SHA256,
    ]
    if not all(checks):
        raise ValueError('Effective T361 Plan A mismatch: ' + str([i for i, ok in enumerate(checks) if not ok]))


def register_t361_stride_consist_task(physical):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    cfg, ppo = t361_stride_consist_configs(physical)
    assert_t361_stride_consist_deltas(physical, cfg, ppo)
    register_policy_class()
    task_registry.register(TASK, F1T361StrideConsistEnv, cfg, ppo)
    return task_registry
