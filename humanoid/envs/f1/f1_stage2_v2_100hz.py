"""F1 100 Hz Stage 2 v2 low-lift continuation environment and configuration.

Resumes weights-only from verified Stage 1 v2 model_3000.pt (9000 cumulative updates)
and applies Q3 X1 Stage 2 (v5_copy) low-lift slow-speed narrowing while preserving all
F1 parallel ankle hardware constraints and 100 Hz stride-2 observation timing:
  * target_feet_height = [0.02, 0.04] m (cycle_time = 0.7 s unchanged).
  * lin_vel_x = [0.1, 0.4] m/s (forward-only slow range, continuous sampling).
  * heading_command = False, yaw_hold = True (gain=1.0, clip=0.25, |raw_yaw_cmd| > 0.15
    turning passthrough, edge recenter) with raw_yaw_cmd stand/mode gating across all
    phase, reward, posture, and velocity-progress hooks.
  * Q3 short stand durations: stand [2,3], lateral [2,3], rotate [2,3], omni [4,6],
    sagittal [2,6] (per-env random order retained from F1RandomOrderEnv).
  * Gentle lateral body-velocity progress bonus (fwd=1.0, lat=0.6, fwd+turn=0.5) with
    lateral_swing_direction = 0.0 (no air_time^2*60 high-lift patch).
  * Unclamped q_des (ankle_limit_enabled = False), dual measured-pose ankle constraints
    (pitch >= -0.38 rad, motor_margin >= 0.35 rad), level-foot swing reference delta,
    full identified DR + delay [2,12]/[0,10] ms + 2 ms ankle delivery.
"""

from math import isclose

import torch
from isaacgym.torch_utils import quat_apply

from humanoid.f1_contract import ROBOT_CONTRACT, nonnegative
from humanoid.f1_stage2_v2_spec import (
    ANKLE_LIMIT_JOINT_LIMIT_RAD,
    ANKLE_MOTOR_MARGIN_SCALE_RAD,
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_JOINTS,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    CYCLE_TIME_S,
    EXPERIMENT_NAME,
    FORWARD_PROGRESS_BONUS_SCALE,
    FORWARD_TURN_PROGRESS_BONUS_SCALE,
    FORWARD_VX_RANGE,
    GAIT_MODES,
    GAIT_TIME_RANGE,
    GOAL_REVISION,
    HEADING_COMMAND,
    ITERATIONS,
    JOINT_SYMMETRY_WEIGHT,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PARENT_CUMULATIVE_ITERATIONS,
    PARENT_ITERATION,
    PROFILE,
    RECIPE,
    SWING_JOINT_DELTA,
    TARGET_FEET_HEIGHT,
    TARGET_FEET_HEIGHT_MAX,
    TASK,
    YAW_HOLD,
    YAW_HOLD_CLIP,
    YAW_HOLD_GAIN,
    YAW_HOLD_TURN_THRESHOLD,
    compute_stand_command_mask,
    compute_yaw_hold_command,
    stage2_velocity_progress_bonus,
)
from .f1_identified_forward_progress_100hz import delay_range
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_stage1_v2_100hz import (
    F1Stage1V2Cfg,
    F1Stage1V2Env,
    MAP_DIR,
    _leaves,
    map_provenance,
)
from .f1_target_speed_ramp_100hz import F1TargetSpeedRamp100HzCfgPPO


class F1Stage2V2Cfg(F1Stage1V2Cfg):
    class env(F1Stage1V2Cfg.env):
        goal_revision = GOAL_REVISION
        recipe = RECIPE
        stage2_warm_start = True
        ankle_limit_enabled = False
        ankle_limit_joint_limit_rad = ANKLE_LIMIT_JOINT_LIMIT_RAD
        ankle_limit_map_dir = str(MAP_DIR)
        ankle_limit_log_in_evaluation = True

    class asset(F1Stage1V2Cfg.asset):
        name = TASK

    class commands(F1Stage1V2Cfg.commands):
        heading_command = HEADING_COMMAND
        yaw_hold = YAW_HOLD
        yaw_hold_gain = YAW_HOLD_GAIN
        yaw_hold_clip = YAW_HOLD_CLIP
        yaw_hold_turn_threshold = YAW_HOLD_TURN_THRESHOLD
        gait = list(GAIT_MODES)
        gait_time_range = {name: list(bounds) for name, bounds in GAIT_TIME_RANGE.items()}

        class ranges(F1Stage1V2Cfg.commands.ranges):
            lin_vel_x = list(FORWARD_VX_RANGE)

    class rewards(F1Stage1V2Cfg.rewards):
        cycle_time = CYCLE_TIME_S
        target_feet_height = TARGET_FEET_HEIGHT
        target_feet_height_max = TARGET_FEET_HEIGHT_MAX
        final_swing_joint_delta_pos = list(SWING_JOINT_DELTA)
        forward_progress_bonus_scale = FORWARD_PROGRESS_BONUS_SCALE
        lateral_progress_bonus_scale = LATERAL_PROGRESS_BONUS_SCALE
        forward_turn_progress_bonus_scale = FORWARD_TURN_PROGRESS_BONUS_SCALE

        class scales(F1Stage1V2Cfg.rewards.scales):
            joint_symmetry = JOINT_SYMMETRY_WEIGHT
            lateral_swing_direction = LATERAL_SWING_DIRECTION_WEIGHT
            ankle_pitch_soft_lower = ANKLE_PITCH_SOFT_LOWER_WEIGHT
            ankle_motor_margin = ANKLE_MOTOR_MARGIN_WEIGHT


class F1Stage2V2Env(F1Stage1V2Env):
    """100 Hz Stage 2 v2 env: Q3 v5_copy yaw_hold + raw_yaw_cmd gating on top of Stage 1 v2.

    Preserves F1WalkingEnv's 100 Hz observation_history_stride=2, F1RandomOrderEnv's
    per-env mode permutation, and F1Stage1V2Env's unclamped q_des + dual measured-pose
    ankle posture rewards.
    """

    def _init_buffers(self):
        super()._init_buffers()
        self.anchor_yaw = torch.zeros(self.num_envs, device=self.device)
        self.raw_yaw_cmd = torch.zeros(self.num_envs, device=self.device)
        self.prev_turning = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _effective_raw_yaw_cmd(self):
        if self.cfg.commands.yaw_hold:
            return self.raw_yaw_cmd
        return self.commands[:, 2]

    def _get_stand_command(self):
        return compute_stand_command_mask(
            self.commands,
            self.raw_yaw_cmd,
            threshold=self.cfg.commands.stand_com_threshold,
            yaw_hold=self.cfg.commands.yaw_hold,
        )

    def _get_phase(self):
        cycle_time = self.cfg.rewards.cycle_time
        if self.cfg.commands.sw_switch:
            stand_command = self._get_stand_command()
            self.phase_length_buf[stand_command] = 0
            phase = (self.phase_length_buf * self.dt / cycle_time + self.gait_start) * (~stand_command)
        else:
            phase = self.episode_length_buf * self.dt / cycle_time + self.gait_start
        return phase

    def _resample_commands(self):
        # Preserve F1RandomOrderEnv per-env mode permutation and capture raw_yaw_cmd
        # only on actual resample boundaries before yaw_hold injects corrections.
        for slot in range(len(self.cfg.commands.gait)):
            boundary = self.episode_length_buf == self.gait_time[:, slot]
            for mode, name in enumerate(self.cfg.commands.gait):
                ids = (boundary & (self.gait_mode_order[:, slot] == mode)).nonzero(
                    as_tuple=False).flatten()
                if len(ids):
                    getattr(self, '_resample_' + name + '_command')(ids)
                    self.raw_yaw_cmd[ids] = self.commands[ids, 2].clone()

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        fwd = quat_apply(self.base_quat[env_ids], self.forward_vec[env_ids])
        self.anchor_yaw[env_ids] = torch.atan2(fwd[:, 1], fwd[:, 0])
        self.prev_turning[env_ids] = False

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        if self.cfg.commands.yaw_hold:
            fwd = quat_apply(self.base_quat, self.forward_vec)
            yaw_now = torch.atan2(fwd[:, 1], fwd[:, 0])
            injected_wz, new_anchor, new_turning = compute_yaw_hold_command(
                self.raw_yaw_cmd,
                self.anchor_yaw,
                yaw_now,
                self.prev_turning,
                gain=self.cfg.commands.yaw_hold_gain,
                clip_val=self.cfg.commands.yaw_hold_clip,
                turn_threshold=getattr(
                    self.cfg.commands, 'yaw_hold_turn_threshold', YAW_HOLD_TURN_THRESHOLD
                ),
            )
            self.anchor_yaw = new_anchor
            self.prev_turning = new_turning
            self.commands[:, 2] = injected_wz

    def _forward_progress_bonus(self):
        return stage2_velocity_progress_bonus(
            self.commands,
            self.raw_yaw_cmd,
            self.base_lin_vel,
            threshold=self.cfg.commands.stand_com_threshold,
            yaw_hold=self.cfg.commands.yaw_hold,
            forward_scale=self.cfg.rewards.forward_progress_bonus_scale,
            lateral_scale=self.cfg.rewards.lateral_progress_bonus_scale,
            forward_turn_scale=self.cfg.rewards.forward_turn_progress_bonus_scale,
        )

    def _reward_default_joint_pos(self):
        # Same directional posture mask as F1DirectionalPostureEnv, but gated by raw_yaw_cmd
        # so small yaw_hold corrections during straight walking never unlock hip_yaw deviation.
        diff = self.dof_pos - self.default_joint_pd_target
        threshold = self.cfg.commands.stand_com_threshold
        lateral = self.commands[:, 1].abs() > threshold
        turning = self._effective_raw_yaw_cmd().abs() > threshold
        posture = diff[:, [1, 2, 5, 7, 8, 11]]
        free = torch.stack((lateral, turning, lateral,
                            lateral, turning, lateral), dim=1)
        constrained = torch.where(free, torch.zeros_like(posture), posture)
        yaw_roll = (torch.norm(constrained[:, :3], dim=1)
                    + torch.norm(constrained[:, 3:], dim=1))
        yaw_roll = torch.clamp(yaw_roll - 0.1, 0, 50)
        return torch.exp(-yaw_roll * 100) - 0.01 * torch.norm(diff, dim=1)

    def _reward_ref_joint_pos(self):
        joint_pos = self.dof_pos.clone()
        pos_target = self.ref_dof_pos.clone()
        stand_command = self._get_stand_command()
        pos_target[stand_command] = self.default_dof_pos.clone()
        diff = joint_pos - pos_target
        r = torch.exp(-2 * torch.norm(diff, dim=1)) - 0.2 * torch.norm(diff, dim=1).clamp(0, 0.5)
        r[stand_command] = 1.0
        return r

    def _reward_feet_air_time(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 40.
        stance_mask = self._get_stance_mask().clone()
        stance_mask[self._get_stand_command()] = 1
        self.contact_filt = torch.logical_or(torch.logical_or(contact, stance_mask), self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * self.contact_filt
        self.feet_air_time += self.dt
        air_time = self.feet_air_time.clamp(0, 0.5) * first_contact
        self.feet_air_time *= ~self.contact_filt
        return air_time.sum(dim=1)

    def _reward_feet_contact_number(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 40.
        stance_mask = self._get_stance_mask().clone()
        stance_mask[self._get_stand_command()] = 1
        reward = torch.where(contact == stance_mask, 1, -1.0)
        return torch.mean(reward, dim=1)

    def _reward_tracking_lin_vel(self):
        stand_command = self._get_stand_command()
        lin_vel_error_square = torch.sum(torch.square(
            self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        lin_vel_error_abs = torch.sum(torch.abs(
            self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        r_square = torch.exp(-lin_vel_error_square * self.cfg.rewards.tracking_sigma)
        r_abs = torch.exp(-lin_vel_error_abs * self.cfg.rewards.tracking_sigma * 2)
        base_r = torch.where(stand_command, r_abs, r_square)
        return base_r + self._forward_progress_bonus()

    def _reward_tracking_ang_vel(self):
        stand_command = self._get_stand_command()
        ang_vel_error_square = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        ang_vel_error_abs = torch.abs(self.commands[:, 2] - self.base_ang_vel[:, 2])
        r_square = torch.exp(-ang_vel_error_square * self.cfg.rewards.tracking_sigma)
        r_abs = torch.exp(-ang_vel_error_abs * self.cfg.rewards.tracking_sigma * 2)
        return torch.where(stand_command, r_abs, r_square)

    def _reward_stand_still(self):
        stand_command = self._get_stand_command()
        r = torch.exp(-torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1))
        return torch.where(stand_command, r.clone(), torch.zeros_like(r))


def stage2_v2_configs(physical, iterations=ITERATIONS):
    """Build Stage 2 v2 env/PPO configs directly at full identified delay & delivery."""
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    iterations = int(iterations)
    if iterations <= 0:
        raise ValueError('iterations must be positive')
    cfg = F1Stage2V2Cfg()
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
    ppo.runner.max_iterations = iterations
    ppo.runner.experiment_name = EXPERIMENT_NAME
    provenance = map_provenance()
    cfg.env.checkpoint_extra = {
        'recipe': RECIPE,
        'init': 'warm_start_stage1_v2_9000',
        'parent_iteration': PARENT_ITERATION,
        'parent_cumulative_iterations': PARENT_CUMULATIVE_ITERATIONS,
        'cumulative_updates': PARENT_CUMULATIVE_ITERATIONS + iterations,
        'heading_command': bool(cfg.commands.heading_command),
        'yaw_hold': {
            'enabled': bool(cfg.commands.yaw_hold),
            'gain': cfg.commands.yaw_hold_gain,
            'clip': cfg.commands.yaw_hold_clip,
            'turn_threshold': cfg.commands.yaw_hold_turn_threshold,
            'raw_yaw_stand_gate': True,
        },
        'gait': list(cfg.commands.gait),
        'gait_time_range': {k: list(v) for k, v in cfg.commands.gait_time_range.items()},
        'lin_vel_x_range': list(cfg.commands.ranges.lin_vel_x),
        'swing_foot_window': [cfg.rewards.target_feet_height,
                              cfg.rewards.target_feet_height_max],
        'cycle_time_s': cfg.rewards.cycle_time,
        'lateral_swing_direction_weight': LATERAL_SWING_DIRECTION_WEIGHT,
        'velocity_progress_bonus': {
            'pure_forward': FORWARD_PROGRESS_BONUS_SCALE,
            'pure_lateral': LATERAL_PROGRESS_BONUS_SCALE,
            'forward_turn': FORWARD_TURN_PROGRESS_BONUS_SCALE,
            'gated_by_raw_yaw': True,
        },
        'joint_symmetry_weight': JOINT_SYMMETRY_WEIGHT,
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
        'delay_curriculum': False,
        'budget_updates': iterations,
    }
    return cfg, ppo


def assert_stage2_v2_deltas(stage1_cfg, stage2_cfg, stage2_ppo, expected_iterations=ITERATIONS):
    """Machine gate: Stage 2 v2 may differ from Stage 1 v2 only in exact declared leaves."""
    base, v2 = {}, {}
    _leaves(stage1_cfg, '', base)
    _leaves(stage2_cfg, '', v2)
    diff = {key for key in set(base) | set(v2) if base.get(key) != v2.get(key)}
    declared = {
        'asset.name',
        'env.goal_revision',
        'env.recipe',
        'env.stage2_warm_start',
        'env.checkpoint_extra',
        'commands.heading_command',
        'commands.yaw_hold',
        'commands.yaw_hold_gain',
        'commands.yaw_hold_clip',
        'commands.yaw_hold_turn_threshold',
        'commands.gait_time_range',
        'commands.ranges.lin_vel_x',
        'rewards.target_feet_height',
        'rewards.target_feet_height_max',
        'rewards.lateral_progress_bonus_scale',
    }
    if diff != declared:
        raise ValueError(f'Unexpected Stage 2 v2 config delta: {sorted(diff ^ declared)}')
    if stage2_cfg.asset.name != TASK:
        raise ValueError('Stage 2 v2 asset.name must be f1_walk_stage2')
    if stage2_cfg.env.ankle_limit_enabled:
        raise ValueError('Stage 2 v2 must NOT clamp policy q_des')
    if stage2_cfg.commands.heading_command:
        raise ValueError('Stage 2 v2 must disable heading_command')
    if not stage2_cfg.commands.yaw_hold:
        raise ValueError('Stage 2 v2 must enable yaw_hold')
    if list(stage2_cfg.commands.ranges.lin_vel_x) != list(FORWARD_VX_RANGE):
        raise ValueError('Stage 2 v2 must narrow lin_vel_x to [0.1, 0.4]')
    if (stage2_cfg.rewards.target_feet_height, stage2_cfg.rewards.target_feet_height_max) != (
            TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX):
        raise ValueError('Stage 2 v2 must narrow swing height window to [0.02, 0.04]')
    if stage2_cfg.rewards.scales.lateral_swing_direction != 0.0:
        raise ValueError('Stage 2 v2 must keep lateral_swing_direction=0.0')
    if stage2_cfg.rewards.lateral_progress_bonus_scale != LATERAL_PROGRESS_BONUS_SCALE:
        raise ValueError('Stage 2 v2 lateral_progress_bonus_scale mismatch')
    if stage2_ppo.runner.experiment_name != EXPERIMENT_NAME:
        raise ValueError('Stage 2 v2 must write to its own experiment directory')
    if stage2_ppo.runner.max_iterations != expected_iterations:
        raise ValueError('Stage 2 v2 budget mismatch')


def register_stage2_v2_task(physical, iterations=ITERATIONS):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    from .f1_stage1_v2_100hz import stage1_v2_configs

    stage1_cfg, _ = stage1_v2_configs(physical)
    cfg, ppo = stage2_v2_configs(physical, iterations=iterations)
    assert_stage2_v2_deltas(stage1_cfg, cfg, ppo, expected_iterations=iterations)
    register_policy_class()
    task_registry.register(TASK, F1Stage2V2Env, cfg, ppo)
    return task_registry
