"""F1 100 Hz Stage 1 v2 base retrain environment and configuration.

From-scratch 6000-update Stage 1 base aligned to F1 parallel ankle hardware
without hard-clamping stance q_des (preserving full push-off & anti-fall torque):
  * Inherits the verified R14 Stage 1 core (Q3 X1 v3b closed loop: heading=True,
    cycle=0.7 s, clearance 0.03-0.06 m, reward_v1 three tightenings, curriculum=False,
    symmetry=0.0, 100 Hz + stride 2, lateral_swing_direction=60, forward_progress=1.5/0.5,
    ActorCriticF1Equivariant).
  * Keeps raw policy q_des unclamped (ankle_limit_enabled=False) so stance torque
    generation via Kp*(q_des - q) is never artificially capped.
  * Constrains ACTUAL simulated ankle posture (self.dof_pos) in all gait modes via:
    1) ankle_pitch_soft_lower: penalizes dof_pos_pitch < -0.38 rad (scale 0.05, weight -1.0)
    2) ankle_motor_margin: penalizes closed-form parallel-map motor margin < 0.35 rad
       on (dof_pos_pitch, dof_pos_roll) (scale 0.10, weight -1.0).
  * Shallows swing_joint_delta to [-0.20, 0.05, -0.11, 0.28, -0.08, 0.0, ...]
    (level-foot sagittal sum = 0.0; peak swing ankle_pitch ref = -0.2835 rad).
  * Uses exp_003/configs/parameter_identification.json with restored DR and
    real F1 hardware timing (action [2,12] ms, feedback [0,10] ms, ankle tau=2 ms).
"""

from math import isclose

import torch

from humanoid.f1_ankle_limit import load_ankle_workspace
from humanoid.f1_contract import ROBOT_CONTRACT, nonnegative
from humanoid.f1_stage1_v2_spec import (
    ANKLE_LIMIT_JOINT_LIMIT_RAD,
    ANKLE_MOTOR_MARGIN_SCALE_RAD,
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_JOINTS,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    DELAY_SEGMENTS,
    EXPERIMENT_NAME,
    FORWARD_PROGRESS_BONUS_SCALE,
    FORWARD_TURN_PROGRESS_BONUS_SCALE,
    GOAL_REVISION,
    ITERATIONS,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PROFILE,
    RECIPE,
    SEGMENT_ITERATIONS,
    SWING_JOINT_DELTA,
    TASK,
    ankle_motor_margin_term,
    ankle_pitch_soft_lower_term,
    symmetric_velocity_progress_bonus,
)
from .f1_clean_stop_env import F1CleanStopEnv
from .f1_identified_forward_progress_100hz import (
    F1IdentifiedForwardProgress100HzCfg,
    delay_range,
    identified_configs,
)
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_stage2_ankle_limit_100hz import (
    F1Stage2AnkleLimit100HzEnv,
    MAP_DIR,
    _leaves,
    map_provenance,
)
from .f1_target_speed_ramp_100hz import F1TargetSpeedRamp100HzCfgPPO


class F1Stage1V2Cfg(F1IdentifiedForwardProgress100HzCfg):
    class env(F1IdentifiedForwardProgress100HzCfg.env):
        goal_revision = GOAL_REVISION
        recipe = RECIPE
        ankle_limit_enabled = False
        ankle_limit_joint_limit_rad = ANKLE_LIMIT_JOINT_LIMIT_RAD
        ankle_limit_map_dir = str(MAP_DIR)
        ankle_limit_log_in_evaluation = True

    class rewards(F1IdentifiedForwardProgress100HzCfg.rewards):
        final_swing_joint_delta_pos = list(SWING_JOINT_DELTA)
        forward_progress_bonus_scale = FORWARD_PROGRESS_BONUS_SCALE
        lateral_progress_bonus_scale = LATERAL_PROGRESS_BONUS_SCALE
        forward_turn_progress_bonus_scale = FORWARD_TURN_PROGRESS_BONUS_SCALE
        ankle_pitch_soft_lower_rad = ANKLE_PITCH_SOFT_LOWER_RAD
        ankle_pitch_soft_lower_scale_rad = ANKLE_PITCH_SOFT_LOWER_SCALE_RAD
        ankle_motor_margin_threshold_rad = ANKLE_MOTOR_MARGIN_THRESHOLD_RAD
        ankle_motor_margin_scale_rad = ANKLE_MOTOR_MARGIN_SCALE_RAD

        class scales(F1IdentifiedForwardProgress100HzCfg.rewards.scales):
            lateral_swing_direction = LATERAL_SWING_DIRECTION_WEIGHT
            ankle_pitch_soft_lower = ANKLE_PITCH_SOFT_LOWER_WEIGHT
            ankle_motor_margin = ANKLE_MOTOR_MARGIN_WEIGHT


class F1Stage1V2Env(F1Stage2AnkleLimit100HzEnv):
    """Stage 1 v2 env: unclamped q_des, clean X1-aligned sagittal sampling & symmetric velocity progress,
    plus measured-pose pitch floor & parallel motor-margin rewards."""

    def _init_buffers(self):
        super()._init_buffers()
        names = list(getattr(self, 'dof_names', []) or [])
        if not names:
            names = list(ROBOT_CONTRACT['joint_names'])
        missing = [name for name in ANKLE_PITCH_JOINTS if name not in names]
        if missing:
            raise ValueError('Missing ankle pitch joints for soft lower reward: '
                             + ', '.join(missing))
        self.ankle_pitch_indices = [names.index(name) for name in ANKLE_PITCH_JOINTS]
        # Load the exact F1 parallel map for measured-pose motor margin supervision
        # (never clamps q_des since ankle_limit_enabled=False -> self.ankle_map is None).
        self.ankle_margin_map = load_ankle_workspace(
            self.cfg.env.ankle_limit_map_dir,
            device=self.device,
            joint_limit_rad=self.cfg.env.ankle_limit_joint_limit_rad,
        )

    def _resample_walk_sagittal_command(self, env_ids):
        """Restore continuous Stage 1 lin_vel_x sampling (bypass F1SagittalTargetEnv 0.4 pin)."""
        F1CleanStopEnv._resample_walk_sagittal_command(self, env_ids)

    def _forward_progress_bonus(self):
        """Symmetric bounded body-velocity linear progress bonus for pure forward & lateral."""
        return symmetric_velocity_progress_bonus(
            self.commands,
            self.base_lin_vel,
            threshold=self.cfg.commands.stand_com_threshold,
            forward_scale=self.cfg.rewards.forward_progress_bonus_scale,
            lateral_scale=self.cfg.rewards.lateral_progress_bonus_scale,
            forward_turn_scale=self.cfg.rewards.forward_turn_progress_bonus_scale,
        )

    def _reward_ankle_pitch_soft_lower(self):
        """All-mode penalty when actual simulated ankle pitch drops below -0.38 rad."""
        cfg = self.cfg.rewards
        pitch = self.dof_pos[:, self.ankle_pitch_indices]
        return ankle_pitch_soft_lower_term(
            pitch,
            floor_rad=cfg.ankle_pitch_soft_lower_rad,
            error_scale_rad=cfg.ankle_pitch_soft_lower_scale_rad,
        )

    def _reward_ankle_motor_margin(self):
        """All-mode penalty when actual (pitch, roll) approaches any FK table motor edge."""
        cfg = self.cfg.rewards
        ids = self.ankle_joint_ids
        actual = self.dof_pos[:, ids]
        margin_l = self.ankle_margin_map.motor_margin(actual[:, 0:2], 'left')
        margin_r = self.ankle_margin_map.motor_margin(actual[:, 2:4], 'right')
        return ankle_motor_margin_term(
            margin_l,
            margin_r,
            threshold_rad=cfg.ankle_motor_margin_threshold_rad,
            error_scale_rad=cfg.ankle_motor_margin_scale_rad,
        ).to(dtype=self.dof_pos.dtype)


def stage1_v2_configs(physical, delay_curriculum=True, init_mode='from_scratch',
                      segment_iterations=SEGMENT_ITERATIONS):
    """Build Stage 1 v2 env/PPO configs with strict physical profile validation."""
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    if init_mode not in ('from_scratch', 'warm_start_r11'):
        raise ValueError('init_mode must be from_scratch or warm_start_r11')
    segment_iterations = int(segment_iterations)
    if segment_iterations <= 0:
        raise ValueError('segment_iterations must be positive')
    total_iterations = segment_iterations * len(DELAY_SEGMENTS)
    cfg = F1Stage1V2Cfg()
    ppo = F1TargetSpeedRamp100HzCfgPPO()
    cfg.asset.file = '{LEGGED_GYM_ROOT_DIR}/' + physical['urdf_relative_path']
    groups = {name.split('_', 1)[1] for name in ROBOT_CONTRACT['joint_names']}
    for field in ('stiffness', 'damping'):
        gains = physical['control'][field]
        if set(gains) != groups:
            raise ValueError(f'{field} must cover all six F1 joint groups')
        setattr(cfg.control, field, {name: nonnegative(value, f'{field}.{name}')
                                     for name, value in gains.items()})
    delay = physical['action_and_feedback_delay']
    if not isclose(cfg.sim.dt, delay['physics_step_s'], rel_tol=1e-7):
        raise ValueError('Delay ranges do not match the simulation step')
    dr = cfg.domain_rand
    dr.add_lag = True
    dr.randomize_lag_timesteps = True
    dr.randomize_lag_timesteps_perstep = False
    dr.lag_timesteps_range = delay_range(delay['action_steps'])
    dr.add_dof_lag = True
    dr.randomize_dof_lag_timesteps = True
    dr.randomize_dof_lag_timesteps_perstep = False
    dr.dof_lag_timesteps_range = delay_range(delay['joint_feedback_steps'])
    delivery = physical['delivery']
    if (not delivery['enabled']
            or set(delivery['joint_names']) != {name for name in ROBOT_CONTRACT['joint_names']
                                               if '_ankle_' in name}):
        raise ValueError('The delivery filter must cover both axes of both ankles')
    train = physical['training']
    cfg.env.num_envs = train['num_envs']
    ppo.seed = train['seed']
    ppo.runner.max_iterations = total_iterations
    ppo.runner.experiment_name = EXPERIMENT_NAME
    provenance = map_provenance()
    cfg.env.checkpoint_extra = {
        'recipe': RECIPE,
        'init': init_mode,
        'lateral_swing_direction_weight': LATERAL_SWING_DIRECTION_WEIGHT,
        'velocity_progress_bonus': {
            'pure_forward': FORWARD_PROGRESS_BONUS_SCALE,
            'pure_lateral': LATERAL_PROGRESS_BONUS_SCALE,
            'forward_turn': FORWARD_TURN_PROGRESS_BONUS_SCALE,
        },
        'sagittal_sampling': 'continuous_lin_vel_x_range',
        'lin_vel_x_range': list(cfg.commands.ranges.lin_vel_x),
        'ankle_target_limiter': 'disabled_in_training_and_deploy',
        'ankle_pitch_soft_lower': {
            'floor_rad': ANKLE_PITCH_SOFT_LOWER_RAD,
            'error_scale_rad': ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
            'weight': ANKLE_PITCH_SOFT_LOWER_WEIGHT,
            'gate': 'all_modes',
            'joints': list(ANKLE_PITCH_JOINTS),
        },
        'ankle_motor_margin': {
            'threshold_rad': ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
            'error_scale_rad': ANKLE_MOTOR_MARGIN_SCALE_RAD,
            'weight': ANKLE_MOTOR_MARGIN_WEIGHT,
            'gate': 'all_modes',
            'map_revision': provenance.get('revision'),
            'map_sha256': provenance['map_source']['sha256'],
            'table_sha256': provenance['table_source']['sha256'],
            'npz_sha256': provenance['npz_sha256'],
        },
        'swing_joint_delta': list(SWING_JOINT_DELTA),
        'swing_foot_window': [cfg.rewards.target_feet_height,
                              cfg.rewards.target_feet_height_max],
        'cycle_time_s': cfg.rewards.cycle_time,
        'heading_command': bool(cfg.commands.heading_command),
        'delay_curriculum': bool(delay_curriculum),
        'delay_segments': [dict(s) for s in DELAY_SEGMENTS] if delay_curriculum else None,
        'segment_iterations': segment_iterations,
        'budget_updates': total_iterations,
    }
    return cfg, ppo


def assert_stage1_v2_deltas(r14_cfg, v2_cfg, v2_ppo, r14_ppo=None, expected_iterations=ITERATIONS):
    """Machine gate: Stage 1 v2 may differ from R14 only in the exact declared leaves."""
    base, v2 = {}, {}
    _leaves(r14_cfg, '', base)
    _leaves(v2_cfg, '', v2)
    diff = {key for key in set(base) | set(v2) if base.get(key) != v2.get(key)}
    declared = {
        'env.goal_revision',
        'env.recipe',
        'env.ankle_limit_enabled',
        'env.ankle_limit_joint_limit_rad',
        'env.ankle_limit_map_dir',
        'env.ankle_limit_log_in_evaluation',
        'env.checkpoint_extra',
        'rewards.final_swing_joint_delta_pos',
        'rewards.forward_progress_bonus_scale',
        'rewards.lateral_progress_bonus_scale',
        'rewards.ankle_pitch_soft_lower_rad',
        'rewards.ankle_pitch_soft_lower_scale_rad',
        'rewards.ankle_motor_margin_threshold_rad',
        'rewards.ankle_motor_margin_scale_rad',
        'rewards.scales.lateral_swing_direction',
        'rewards.scales.ankle_pitch_soft_lower',
        'rewards.scales.ankle_motor_margin',
    }
    undeclared = diff - declared
    if undeclared:
        raise ValueError('Undeclared Stage 1 v2 config deltas: ' + ', '.join(sorted(undeclared)))
    missing = declared - diff
    if missing:
        raise ValueError('Declared Stage 1 v2 deltas did not take effect: ' + ', '.join(sorted(missing)))
    if v2_cfg.env.ankle_limit_enabled:
        raise ValueError('Stage 1 v2 must NOT hard-clamp policy q_des (ankle_limit_enabled=False)')
    if v2_cfg.rewards.scales.lateral_swing_direction != 0.0:
        raise ValueError('Stage 1 v2 must disable ungated lateral_swing_direction (expected 0.0)')
    if (v2_cfg.rewards.forward_progress_bonus_scale != FORWARD_PROGRESS_BONUS_SCALE
            or v2_cfg.rewards.lateral_progress_bonus_scale != LATERAL_PROGRESS_BONUS_SCALE):
        raise ValueError('Stage 1 v2 requires symmetric forward/lateral body-velocity progress scales (1.0/1.0)')
    if list(v2_cfg.commands.ranges.lin_vel_x) != [-0.4, 1.2]:
        raise ValueError('Stage 1 v2 base must retain X1 Stage 1 lin_vel_x=[-0.4, 1.2]')
    if not v2_cfg.commands.heading_command:
        raise ValueError('Stage 1 v2 base must keep heading_command=True (Q3 X1 route rule)')
    if v2_cfg.commands.curriculum:
        raise ValueError('Stage 1 v2 base must keep commands.curriculum=False')
    if v2_cfg.rewards.scales.joint_symmetry != 0.0:
        raise ValueError('Stage 1 v2 base must keep joint_symmetry=0.0 (reserved for Stage 2)')
    if v2_ppo.runner.experiment_name != EXPERIMENT_NAME:
        raise ValueError('Unexpected Stage 1 v2 experiment name')
    if v2_ppo.runner.max_iterations != expected_iterations:
        raise ValueError(f'Stage 1 v2 budget mismatch: expected {expected_iterations}, got {v2_ppo.runner.max_iterations}')
    if r14_ppo is not None:
        a, b = {}, {}
        _leaves(r14_ppo, '', a)
        _leaves(v2_ppo, '', b)
        ppo_diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        allowed = {'runner.experiment_name'}
        if expected_iterations != r14_ppo.runner.max_iterations:
            allowed.add('runner.max_iterations')
        if ppo_diff - allowed or allowed - ppo_diff:
            raise ValueError('Unexpected Stage 1 v2 PPO deltas: ' + ', '.join(sorted(ppo_diff)))
    return diff


def register_stage1_v2_task(physical, delay_curriculum=True, init_mode='from_scratch',
                            segment_iterations=SEGMENT_ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    cfg, ppo = stage1_v2_configs(
        physical,
        delay_curriculum=delay_curriculum,
        init_mode=init_mode,
        segment_iterations=segment_iterations,
    )
    r14_cfg, r14_ppo = identified_configs(physical)
    expected_iterations = int(segment_iterations) * len(DELAY_SEGMENTS)
    assert_stage1_v2_deltas(r14_cfg, cfg, ppo, r14_ppo, expected_iterations=expected_iterations)
    assert isclose(cfg.sim.dt * cfg.control.decimation, POLICY_DT, rel_tol=1e-7)
    register_policy_class()
    task_registry.register(TASK, F1Stage1V2Env, cfg, ppo)
    return task_registry
