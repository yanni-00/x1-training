"""Independent A/B configs; compare every leaf against the unchanged T203 recipe."""

from math import isclose

from humanoid.f1_r14_hedge_spec import TOTAL_UPDATES, TRACKS
from .f1_stage1_v2_100hz import _leaves
from .f1_stage1_r14_safe_100hz import F1Stage1R14SafeEnv, stage1_r14_safe_configs
from .f1_stage2_v3_100hz import F1Stage2V3Env


class F1Stage1R14MidlagEnv(F1Stage1R14SafeEnv):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        # Parent V3 restores 7 ms AFTER identification. A overrides it last.
        self.cfg.domain_rand.enable_delivery = True
        self.cfg.domain_rand.delivery_tau_d = TRACKS['A']['tau_s']


class F1Stage2R14NominalMildEnv(F1Stage2V3Env):
    pass


def hedge_configs(physical, track):
    spec = TRACKS[track]
    cfg, ppo = stage1_r14_safe_configs(physical, TOTAL_UPDATES)
    cfg.env.recipe = spec['recipe']
    cfg.env.goal_revision = spec['goal_revision']
    cfg.domain_rand.lag_timesteps_range = list(spec['action_ms'])
    cfg.domain_rand.dof_lag_timesteps_range = list(spec['feedback_ms'])
    cfg.domain_rand.delivery_tau_d = spec['tau_s']
    ppo.runner.experiment_name = spec['experiment_name']
    if track == 'B':
        cfg.asset.name = spec['task']
        cfg.env.stage2_warm_start = True
        cfg.commands.heading_command = False
        cfg.commands.yaw_hold = True
        cfg.commands.yaw_hold_gain = 1.0
        cfg.commands.yaw_hold_clip = 0.25
        cfg.commands.yaw_hold_turn_threshold = 0.15
        cfg.commands.ranges.lin_vel_x = [0.1, 0.4]
        cfg.rewards.target_feet_height = 0.02
        cfg.rewards.target_feet_height_max = 0.04
        cfg.rewards.scales.ankle_pitch_soft_lower = -0.5
        cfg.rewards.scales.ankle_motor_margin = -0.5
    extra = dict(cfg.env.checkpoint_extra)
    extra.update({
        'recipe': spec['recipe'], 'hedge_track': track, 'reference_recipe': 'stage1_r14_ankle_safe_100hz',
        'final_delay_action_ms': list(spec['action_ms']),
        'final_delay_feedback_ms': list(spec['feedback_ms']), 'delivery_tau_s_override': spec['tau_s'],
        'heading_command': bool(cfg.commands.heading_command),
        'yaw_hold': {'enabled': bool(cfg.commands.yaw_hold), 'raw_yaw_stand_gate': track == 'B'},
        'lin_vel_x_range': list(cfg.commands.ranges.lin_vel_x),
        'swing_foot_window': [cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max],
        'ankle_pitch_soft_lower': dict(extra['ankle_pitch_soft_lower'], weight=cfg.rewards.scales.ankle_pitch_soft_lower),
        'ankle_motor_margin': dict(extra['ankle_motor_margin'], weight=cfg.rewards.scales.ankle_motor_margin),
    })
    # T203 acceptance remains intact except A's explicitly raised forward-speed gate.
    import copy
    extra['acceptance'] = copy.deepcopy(extra['acceptance'])
    if track == 'A':
        extra['acceptance']['forward_vx_min'] = spec['forward_acceptance_vx_min']
    cfg.env.checkpoint_extra = extra
    return cfg, ppo


def assert_hedge_deltas(physical, track, cfg, ppo):
    base, base_ppo = stage1_r14_safe_configs(physical, TOTAL_UPDATES)
    a, b = {}, {}
    _leaves(base, '', a)
    _leaves(cfg, '', b)
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    allowed = {'env.recipe', 'env.goal_revision', 'env.checkpoint_extra'}
    if track == 'A':
        allowed |= {'domain_rand.lag_timesteps_range', 'domain_rand.dof_lag_timesteps_range',
                    'domain_rand.delivery_tau_d'}
    else:
        allowed |= {'asset.name', 'env.stage2_warm_start', 'commands.heading_command',
                    'commands.yaw_hold', 'commands.yaw_hold_gain', 'commands.yaw_hold_clip',
                    'commands.yaw_hold_turn_threshold', 'commands.ranges.lin_vel_x',
                    'rewards.target_feet_height', 'rewards.target_feet_height_max',
                    'rewards.scales.ankle_pitch_soft_lower', 'rewards.scales.ankle_motor_margin'}
    if diff - allowed:
        raise ValueError('Undeclared hedge delta: ' + str(sorted(diff - allowed)))
    p, q = {}, {}
    _leaves(base_ppo, '', p)
    _leaves(ppo, '', q)
    if {k for k in set(p) | set(q) if p.get(k) != q.get(k)} != {'runner.experiment_name'}:
        raise ValueError('Only PPO experiment directory may differ from T203')
    assert_hedge_values(track, cfg, ppo)
    return sorted(diff)


def assert_hedge_values(track, cfg, ppo):
    spec = TRACKS[track]
    dr = cfg.domain_rand
    conditions = [
        cfg.env.recipe == spec['recipe'], cfg.env.nominal_identification is True,
        cfg.env.ankle_limit_enabled is False, cfg.rewards.forward_progress_bonus_scale == 1.5,
        cfg.rewards.lateral_progress_bonus_scale == 1.0, cfg.rewards.forward_turn_progress_bonus_scale == 0.5,
        cfg.commands.gait_time_range['stand'] == [2, 3], cfg.rewards.cycle_time == 0.7,
        cfg.rewards.scales.lateral_swing_direction == 0.0,
        cfg.rewards.scales.joint_symmetry == 0.0, cfg.env.observation_history_stride == 2,
        isclose(cfg.sim.dt * cfg.control.decimation, 0.01), ppo.seed == 5,
        ppo.runner.max_iterations == TOTAL_UPDATES, ppo.runner.experiment_name == spec['experiment_name'],
        list(dr.lag_timesteps_range) == spec['action_ms'], list(dr.dof_lag_timesteps_range) == spec['feedback_ms'],
        dr.enable_delivery and isclose(dr.delivery_tau_d, spec['tau_s']),
        dr.add_lag and dr.add_dof_lag and dr.randomize_lag_timesteps and dr.randomize_dof_lag_timesteps,
        not dr.randomize_lag_timesteps_perstep and not dr.randomize_dof_lag_timesteps_perstep,
        cfg.env.checkpoint_extra['delay_curriculum'] is False,
        ppo.runner.policy_class_name == 'ActorCriticF1Equivariant',
        cfg.commands.heading_command == (track == 'A'), cfg.commands.yaw_hold == (track == 'B'),
        list(cfg.commands.ranges.lin_vel_x) == ([-0.4, 1.2] if track == 'A' else [0.1, 0.4]),
        [cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max] == ([0.03, 0.06] if track == 'A' else [0.02, 0.04]),
        cfg.rewards.scales.ankle_pitch_soft_lower == (-1.0 if track == 'A' else -0.5),
        cfg.rewards.scales.ankle_motor_margin == (-1.0 if track == 'A' else -0.5),
    ]
    if not all(conditions):
        raise ValueError('Effective hedge spec mismatch: ' + str([i for i, v in enumerate(conditions) if not v]))


def register_hedge_task(physical, track):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    cfg, ppo = hedge_configs(physical, track)
    assert_hedge_deltas(physical, track, cfg, ppo)
    register_policy_class()
    task_registry.register(TRACKS[track]['task'], F1Stage1R14MidlagEnv if track == 'A' else F1Stage2R14NominalMildEnv, cfg, ppo)
    return task_registry
