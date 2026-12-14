"""F1 100 Hz stage two: ankle joint-target workspace limit (+ optional low swing foot).

Owner order (oma-runs/f1-walking-100hz/all-can-see-it.md): warm-start from the
identified r14 checkpoint, keep the r14 dynamics/005 URDF/PD/forward rewards/
command sampling/observation format, add the deployment ankle limiter on the raw
PD target and a linear penalty on the projected amount, and run two groups:
  A: limiter + penalty only
  B: A plus the swing-foot clearance window lowered from 3-6 cm to 2-4 cm

The limiter must match the real machine rule exactly; the torch port lives in
humanoid/f1_ankle_limit.py and is checked against a compiled C++ probe.
"""
import json
from math import isclose

import torch

from humanoid.f1_ankle_limit import load_ankle_workspace
from humanoid.f1_step_events import StepEventStats, StepEventTracker
from humanoid.f1_contract import CONFIG_ROOT, ROBOT_CONTRACT, nonnegative
from .f1_identified_forward_progress_100hz import (
    PROFILE,
    delay_range,
    identified_configs,
)
from .f1_identified_forward_progress_100hz import F1IdentifiedForwardProgress100HzCfg
from .f1_forward_progress_100hz import F1ForwardProgress100HzEnv
from .f1_lateral_swing_direction_100hz import POLICY_DT
from .f1_target_speed_ramp_100hz import F1TargetSpeedRamp100HzCfgPPO

TASK = 'f1_walk_stage2'
GOAL_REVISION = 'F1-WALK-100HZ-v2'
ITERATIONS = 2500
GROUP_EXPERIMENT_NAME = {
    'A': 'f1_walk_stage2_100hz_ankle_limit_A',
    'B': 'f1_walk_stage2_100hz_ankle_limit_B',
    'C': 'f1_walk_stage2_100hz_low_lift_penalty',
    'D': 'f1_walk_stage2_100hz_low_lift_v2',
}
GROUPS = tuple(GROUP_EXPERIMENT_NAME)
BUDGET_BY_GROUP = {'A': 2500, 'B': 2500, 'C': 2500, 'D': 1500}
# Group D recalibration (owner 2026-12-05): reward terms are multiplied by dt and
# logged per episode second, so the old -0.10 gave ~0.0016/s. A replay carries
# 1.60 m/s of accumulated lift above 4 cm (footfall events: 2.8/s, chatter 0.1-0.4
# events/s, early touchdowns 0.1-0.3 events/s); these scales give ~0.16/s
# (30% of ref_joint_pos) and ~0.02-0.04/s for contact timing.
HIGH_LIFT_PENALTY_SCALE_V2 = -10.0
CONTACT_TIMING_PENALTY_SCALE = -0.10
# Group C: continuous swing-phase penalty above this lift (m). Calibrated on the
# group A replay: with the accumulated feet_height metric, A carries 1.60 m/s of
# excess above 0.04 m (both feet). Scale -0.10 gives ~0.16/s, about 30 % of the
# ref_joint_pos term (0.535/s): a materially stronger signal than the reward-only
# clearance window (~0.054/s), while keeping A's window and all other terms intact.
HIGH_LIFT_THRESHOLD_M = 0.04
HIGH_LIFT_PENALTY_SCALE = -0.10
ANKLE_LIMIT_JOINT_LIMIT_RAD = 0.523599   # rl_x1.yaml ankle_target_limit.joint_limit_rad
ANKLE_LIMIT_MARGIN_RAD = 0.07            # rl_x1.yaml ankle_target_limit.margin_rad
ANKLE_LIMIT_PENALTY_SCALE = -1.0         # linear penalty on the projected radius (rad)
PROJECTION_TOL = 1e-12                   # shared projection decision (training and replay)
MAP_DIR = CONFIG_ROOT / 'ankle_map'
ANKLE_JOINT_NAMES = ('left_ankle_pitch_joint', 'left_ankle_roll_joint',
                     'right_ankle_pitch_joint', 'right_ankle_roll_joint')


def map_provenance():
    return json.loads((MAP_DIR / 'provenance.json').read_text(encoding='utf-8'))


class F1Stage2AnkleLimitACfg(F1IdentifiedForwardProgress100HzCfg):
    """Group A: deployment ankle limiter + projection penalty, stage-one feet window."""

    class env(F1IdentifiedForwardProgress100HzCfg.env):
        goal_revision = GOAL_REVISION
        stage2_group = 'A'
        stage2_warm_start = True
        ankle_limit_enabled = True
        ankle_limit_joint_limit_rad = ANKLE_LIMIT_JOINT_LIMIT_RAD
        ankle_limit_margin_rad = ANKLE_LIMIT_MARGIN_RAD
        ankle_limit_map_dir = str(MAP_DIR)
        ankle_limit_log_in_evaluation = True

    class asset(F1IdentifiedForwardProgress100HzCfg.asset):
        name = TASK

    class rewards(F1IdentifiedForwardProgress100HzCfg.rewards):
        class scales(F1IdentifiedForwardProgress100HzCfg.rewards.scales):
            ankle_limit_projection = ANKLE_LIMIT_PENALTY_SCALE


class F1Stage2AnkleLimitBCfg(F1Stage2AnkleLimitACfg):
    """Group B: identical to A, only the swing-foot clearance window is lowered."""

    class env(F1Stage2AnkleLimitACfg.env):
        stage2_group = 'B'

    class rewards(F1Stage2AnkleLimitACfg.rewards):
        target_feet_height = 0.02
        target_feet_height_max = 0.04


class F1Stage2LowLiftPenaltyCfg(F1Stage2AnkleLimitACfg):
    """Group C: group A plus a continuous penalty for swing lift above 4 cm.

    The group A clearance window (0.03-0.06 m) is reward-only above the band, so
    lowering the window did not lower the swing peaks. C keeps A's windows and
    adds a per-step negative term proportional to how far the accumulated swing
    lift exceeds 0.04 m; A is the unchanged control.
    """

    class env(F1Stage2AnkleLimitACfg.env):
        stage2_group = 'C'

    class rewards(F1Stage2AnkleLimitACfg.rewards):
        high_lift_threshold = HIGH_LIFT_THRESHOLD_M

        class scales(F1Stage2AnkleLimitACfg.rewards.scales):
            high_lift_penalty = HIGH_LIFT_PENALTY_SCALE


class F1Stage2LowLiftV2Cfg(F1Stage2AnkleLimitACfg):
    """Group D (new C): A + 2-4 cm clearance window + calibrated continuous
    high-lift penalty + contact-timing penalties driven by the shared step-event
    definition (chatter and early touchdowns). 1500 updates from r14_6000."""

    class env(F1Stage2AnkleLimitACfg.env):
        stage2_group = 'D'
        step_event_tracking = True

    class rewards(F1Stage2AnkleLimitACfg.rewards):
        target_feet_height = 0.02
        target_feet_height_max = 0.04
        high_lift_threshold = HIGH_LIFT_THRESHOLD_M

        class scales(F1Stage2AnkleLimitACfg.rewards.scales):
            high_lift_penalty = HIGH_LIFT_PENALTY_SCALE_V2
            contact_timing_penalty = CONTACT_TIMING_PENALTY_SCALE


class F1Stage2AnkleLimit100HzEnv(F1ForwardProgress100HzEnv):
    """Forward-progress task with the ankle workspace limiter in front of the PD target."""

    def _init_buffers(self):
        super()._init_buffers()
        cfg = self.cfg.env
        self.ankle_joint_ids = torch.tensor(
            [ROBOT_CONTRACT['joint_names'].index(name) for name in ANKLE_JOINT_NAMES],
            dtype=torch.long, device=self.device)
        if cfg.ankle_limit_enabled:
            self.ankle_map = load_ankle_workspace(
                cfg.ankle_limit_map_dir, device=self.device,
                joint_limit_rad=cfg.ankle_limit_joint_limit_rad,
                margin_rad=cfg.ankle_limit_margin_rad)
        else:
            self.ankle_map = None
        # Per-env, per-side (left/right), per-phase (swing=0, stance=1) accumulators.
        # Counters are updated per physics step on the target that actually enters PD.
        shape = (self.num_envs, 2, 2)
        self.ankle_stat_steps = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.ankle_stat_projected = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.ankle_stat_unsupported = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.ankle_stat_margin_projected = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.ankle_stat_projection = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.ankle_stat_projection_max = torch.zeros(shape, dtype=torch.float64, device=self.device)
        self.ankle_projection = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._ankle_cache_epoch = -1
        self._ankle_cache_out = None
        self.ankle_log = []
        # Shared step-event tracking (group D): one footfall = liftoff -> touchdown
        # with debounced thresholds; training rewards and Q3 replay share this.
        self.step_events_enabled = bool(getattr(cfg, 'step_event_tracking', False))
        if self.step_events_enabled:
            self.step_tracker = StepEventTracker(self.num_envs, self.device, self.dt)
            self.step_stats = StepEventStats(self.num_envs, self.device)
        else:
            self.step_tracker = None
            self.step_stats = None
        self._step_chatter = torch.zeros(self.num_envs, device=self.device)
        self._step_early = torch.zeros(self.num_envs, device=self.device)
        self._swing_height = torch.zeros((self.num_envs, 2), device=self.device)

    def _ankle_scaled_action_constrain(self, actions_scaled):
        """Clamp the final ankle target before it enters the action delay line.

        ``Limit`` is a static per-target map, so clamping the target and delaying
        it commutes with clamping the delayed target: the PD receives exactly the
        clamped deployment target. ``reset_idx`` refills the freshly zeroed lag
        buffer with the clamped neutral target, so the reset window cannot bypass
        the projection either. The limiter runs once per policy step (epoch cache):
        ``actions_scaled`` repeats for every physics substep of a decimation.
        """
        if self.ankle_map is None:
            return actions_scaled
        epoch = int(self.common_step_counter)
        if self._ankle_cache_epoch == epoch and self._ankle_cache_out is not None:
            return self._ankle_cache_out
        with torch.no_grad():
            ids = self.ankle_joint_ids
            raw_target = actions_scaled + self.default_dof_pos + self.motor_offsets
            raw_ankle = raw_target[:, ids].to(torch.float64)
            limited_left, info_left = self.ankle_map.limit_with_info(raw_ankle[:, 0:2], 'left')
            limited_right, info_right = self.ankle_map.limit_with_info(raw_ankle[:, 2:4], 'right')
            limited_ankle = torch.cat((limited_left, limited_right), dim=1)
            delta = (raw_ankle - limited_ankle).abs()
            distance = torch.stack((torch.hypot(delta[:, 0], delta[:, 1]),
                                    torch.hypot(delta[:, 2], delta[:, 3])), dim=1)
            projected = distance > PROJECTION_TOL
            unsupported = torch.stack((~info_left['supports_raw'],
                                       ~info_right['supports_raw']), dim=1)
            margin_projected = projected & ~unsupported
            self._record_ankle_stats(projected, unsupported, margin_projected, distance)
            self.ankle_projection = distance.sum(dim=1).to(torch.float)

            if (self.cfg.env.execution_mode == 'evaluation'
                    and getattr(self.cfg.env, 'ankle_limit_log_in_evaluation', False)
                    and len(self.ankle_log) < self.max_episode_length):
                actual = self.dof_pos[0, ids].to(torch.float64)[None, :]
                entry = [float(self.episode_length_buf[0]) * self.dt]
                entry.extend(raw_ankle[0].tolist())
                entry.extend(limited_ankle[0].tolist())
                entry.extend(actual[0].tolist())
                boundary_limited_left = self.ankle_map.boundary_radius(
                    limited_left[0:1], 'left')
                boundary_limited_right = self.ankle_map.boundary_radius(
                    limited_right[0:1], 'right')
                boundary_actual_left = self.ankle_map.boundary_radius(
                    actual[0:1, 0:2], 'left')
                boundary_actual_right = self.ankle_map.boundary_radius(
                    actual[0:1, 2:4], 'right')
                entry.extend((float(boundary_limited_left[0]),
                              float(boundary_limited_right[0]),
                              float(boundary_actual_left[0]),
                              float(boundary_actual_right[0])))
                entry.extend((int(bool(info_left['supports_raw'][0])),
                              int(bool(info_right['supports_raw'][0])),
                              int(bool(info_left['supports_limited'][0])),
                              int(bool(info_right['supports_limited'][0]))))
                self.ankle_log.append(entry)

            deviation = (limited_ankle
                         - self.default_dof_pos[:, ids].to(torch.float64)
                         - self.motor_offsets[:, ids].to(torch.float64))
            out = actions_scaled.clone()
            out[:, ids] = deviation.to(actions_scaled.dtype)
        self._ankle_cache_epoch = epoch
        self._ankle_cache_out = out
        return out

    def _post_refresh_step_hook(self):
        """Debounced step events for the current policy step (before rewards)."""
        if self.step_tracker is None:
            return
        feet = self.feet_indices
        force = self.contact_forces[:, feet, 2]
        foot_xy = self.rigid_state[:, feet, 0:2].to(torch.float64)
        foot_z = self.rigid_state[:, feet, 2].to(torch.float64)
        stance = self._get_stance_mask() > 0.5
        batch = self.step_tracker.update(force, foot_xy, foot_z, stance)
        moving = torch.linalg.vector_norm(self.commands[:, :3], dim=1) > self.cfg.commands.stand_com_threshold
        self.step_stats.update(batch, self.dt, moving)
        self._step_chatter = batch.chatter.to(torch.float).sum(dim=1) * moving
        self._step_early = batch.early_touchdown.to(torch.float).sum(dim=1) * moving
        self._swing_height = batch.lift_height.to(torch.float) * moving.unsqueeze(-1)

    def _reward_contact_timing_penalty(self):
        """Per-event cost. Cancel the common dt factor for this discrete reward."""
        return (self._step_chatter + self._step_early) / self.dt

    def _reward_feet_clearance(self):
        if self.step_tracker is None:
            return super()._reward_feet_clearance()
        rewards = self.cfg.rewards
        height = self._swing_height
        return ((height > rewards.target_feet_height) &
                (height < rewards.target_feet_height_max)).sum(dim=1)

    def _record_ankle_stats(self, projected, unsupported, margin_projected, distance):
        """Accumulate rates/magnitudes per side and gait phase on the PD-path target."""
        with torch.no_grad():
            stance = self._get_stance_mask() > 0.5  # (N, 2), left/right
        for side in range(2):
            for phase in (0, 1):  # 0 swing, 1 stance
                mask = (stance[:, side] == bool(phase)).to(torch.float64)
                self.ankle_stat_steps[:, side, phase] += mask
                self.ankle_stat_projected[:, side, phase] += projected[:, side].to(torch.float64) * mask
                self.ankle_stat_unsupported[:, side, phase] += unsupported[:, side].to(torch.float64) * mask
                self.ankle_stat_margin_projected[:, side, phase] += (
                    margin_projected[:, side].to(torch.float64) * mask)
                self.ankle_stat_projection[:, side, phase] += distance[:, side] * mask
                self.ankle_stat_projection_max[:, side, phase] = torch.maximum(
                    self.ankle_stat_projection_max[:, side, phase], distance[:, side] * mask)

    def _reward_ankle_limit_projection(self):
        """Linear penalty on the projected ankle target distance (sum of both sides, rad)."""
        return self.ankle_projection

    def _reward_high_lift_penalty(self):
        """Penalize excess height using each group's clearance measurement.

        Group D shares actual liftoff height with its clearance reward. Group C
        retains the reference-phase calculation for its archived model.
        """
        threshold = getattr(self.cfg.rewards, 'high_lift_threshold', None)
        if threshold is None:
            return torch.zeros(self.num_envs, device=self.device)
        if self.step_tracker is not None:
            return (self._swing_height - float(threshold)).clamp_min(0.0).sum(dim=1)
        excess = torch.clamp(self.feet_height - float(threshold), min=0.0)
        swing = 1.0 - self._get_stance_mask()
        return torch.sum(excess * swing, dim=1)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        ankle_episode = {}
        with torch.no_grad():
            steps = self.ankle_stat_steps[env_ids]
            per_phase = steps.clamp(min=1.0)
            for side, side_name in enumerate(('left', 'right')):
                for phase, phase_name in ((0, 'swing'), (1, 'stance')):
                    denominator = per_phase[:, side, phase].sum()
                    ankle_episode[f'ankle_projection_rate_{side_name}_{phase_name}'] = (
                        self.ankle_stat_projected[env_ids][:, side, phase].sum()
                        / denominator).to(torch.float)
                    ankle_episode[f'ankle_unsupported_rate_{side_name}_{phase_name}'] = (
                        self.ankle_stat_unsupported[env_ids][:, side, phase].sum()
                        / denominator).to(torch.float)
                    ankle_episode[f'ankle_margin_projected_rate_{side_name}_{phase_name}'] = (
                        self.ankle_stat_margin_projected[env_ids][:, side, phase].sum()
                        / denominator).to(torch.float)
                    ankle_episode[f'ankle_projection_mean_{side_name}_{phase_name}'] = (
                        self.ankle_stat_projection[env_ids][:, side, phase].sum()
                        / denominator).to(torch.float)
                    ankle_episode[f'ankle_projection_max_{side_name}_{phase_name}'] = (
                        self.ankle_stat_projection_max[env_ids][:, side, phase].max()).to(torch.float)
        super().reset_idx(env_ids)
        self.ankle_stat_steps[env_ids] = 0.0
        self.ankle_stat_projected[env_ids] = 0.0
        self.ankle_stat_unsupported[env_ids] = 0.0
        self.ankle_stat_margin_projected[env_ids] = 0.0
        self.ankle_stat_projection[env_ids] = 0.0
        self.ankle_stat_projection_max[env_ids] = 0.0
        self.ankle_projection[env_ids] = 0.0
        self._ankle_cache_epoch = -1
        self._ankle_cache_out = None
        # The reset zeroes the action lag buffer; refill the ankle rows with the
        # clamped neutral target so the delayed PD target is compliant even before
        # the first post-reset action has propagated through the delay line.
        if self.ankle_map is not None and getattr(self.cfg.domain_rand, 'add_lag', False):
            ids = self.ankle_joint_ids
            with torch.no_grad():
                # default_dof_pos is a single (1, num_dof) row; broadcast to the reset envs.
                neutral_default = self.default_dof_pos[:, ids]
                neutral_offset = self.motor_offsets[env_ids][:, ids]
                raw_neutral = (neutral_default + neutral_offset).to(torch.float64)
                left_neutral, _ = self.ankle_map.limit_with_info(raw_neutral[:, 0:2], 'left')
                right_neutral, _ = self.ankle_map.limit_with_info(raw_neutral[:, 2:4], 'right')
                limited_neutral = torch.cat((left_neutral, right_neutral), dim=1)
                deviation = (limited_neutral - neutral_default.to(torch.float64)
                             - neutral_offset.to(torch.float64)).to(self.lag_buffer.dtype)
                self.lag_buffer[env_ids.unsqueeze(1), ids.unsqueeze(0), :] = deviation[:, :, None]
        step_episode = {}
        if self.step_stats is not None:
            step_episode = {key: value.mean().to(torch.float)
                            for key, value in self.step_stats.summary(env_ids).items()}
            self.step_stats.reset(env_ids)
            self.step_tracker.reset(env_ids)
        if 'episode' in self.extras:
            self.extras['episode'].update(ankle_episode)
            self.extras['episode'].update(step_episode)

    def dump_ankle_log(self, path):
        """Write the evaluation ankle-target trace (env 0) as CSV.

        ``boundary_*`` columns are the TRUE workspace boundary along each ray
        from neutral (``AnkleWorkspace.boundary_radius``), independent of the
        configured limiter margin.
        """
        import csv
        with open(path, 'w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_s',
                             'raw_left_pitch', 'raw_left_roll',
                             'raw_right_pitch', 'raw_right_roll',
                             'limited_left_pitch', 'limited_left_roll',
                             'limited_right_pitch', 'limited_right_roll',
                             'actual_left_pitch', 'actual_left_roll',
                             'actual_right_pitch', 'actual_right_roll',
                             'boundary_left_limited', 'boundary_right_limited',
                             'boundary_left_actual', 'boundary_right_actual',
                             'supports_raw_left', 'supports_raw_right',
                             'supports_limited_left', 'supports_limited_right'])
            writer.writerows(self.ankle_log)


def stage2_configs(physical, group):
    """Build the stage-2 env/PPO configs with the same identified validation as r14."""
    if group not in GROUPS:
        raise ValueError('Stage-2 group must be one of ' + ', '.join(GROUPS))
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    cfg = {'A': F1Stage2AnkleLimitACfg,
           'B': F1Stage2AnkleLimitBCfg,
           'C': F1Stage2LowLiftPenaltyCfg,
           'D': F1Stage2LowLiftV2Cfg}[group]()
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
    ppo.runner.max_iterations = BUDGET_BY_GROUP[group]
    ppo.runner.experiment_name = GROUP_EXPERIMENT_NAME[group]
    provenance = map_provenance()
    cfg.env.checkpoint_extra = {
        'stage2_group': group,
        'ankle_limit': {
            'enabled': True,
            'joint_limit_rad': cfg.env.ankle_limit_joint_limit_rad,
            'margin_rad': cfg.env.ankle_limit_margin_rad,
            'map_revision': provenance.get('revision'),
            'map_sha256': provenance['map_source']['sha256'],
            'table_sha256': provenance['table_source']['sha256'],
            'npz_sha256': provenance['npz_sha256'],
        },
        'ankle_limit_penalty_scale': ANKLE_LIMIT_PENALTY_SCALE,
        'swing_foot_window': [cfg.rewards.target_feet_height,
                              cfg.rewards.target_feet_height_max],
        'high_lift': {'threshold_m': getattr(cfg.rewards, 'high_lift_threshold', None),
                      'penalty_scale': getattr(cfg.rewards.scales, 'high_lift_penalty', 0.0)},
        'contact_timing_penalty_scale': getattr(cfg.rewards.scales, 'contact_timing_penalty', 0.0),
        'step_event_revision': 2,
        'step_event_definition': ('liftoff->touchdown; on 40N/off 5N; min_air 0.05s; '
                                  'min_stance 0.05s; chatter and early touchdowns reported'),
        'budget_updates': BUDGET_BY_GROUP[group],
    }
    return cfg, ppo


def _leaves(value, prefix, out):
    """Flatten a cfg object tree into {path: leaf} for exact delta checking."""
    if isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
        out[prefix] = value
        return
    names = [name for name in dir(value) if not name.startswith('_')]
    for name in names:
        try:
            child = getattr(value, name)
        except Exception:  # pragma: no cover - defensive
            continue
        if callable(child) and not isinstance(child, type):
            continue
        path = prefix + '.' + name if prefix else name
        if isinstance(child, (str, int, float, bool, type(None), list, tuple, dict)):
            out[path] = child
        elif isinstance(child, type) or hasattr(child, '__dict__'):
            _leaves(child, path, out)
        else:
            out[path] = child


def assert_only_declared_deltas(r14_cfg, stage2_cfg, stage2_ppo, group, r14_ppo=None):
    """Machine gate: the stage-2 cfg may differ from r14 only in the declared leaves."""
    if group not in GROUPS:
        raise ValueError('Stage-2 group must be one of ' + ', '.join(GROUPS))
    base, stage = {}, {}
    _leaves(r14_cfg, '', base)
    _leaves(stage2_cfg, '', stage)
    diff = {key for key in set(base) | set(stage) if base.get(key) != stage.get(key)}
    declared = {
        'env.goal_revision',
        'env.stage2_group',
        'env.stage2_warm_start',
        'env.ankle_limit_enabled',
        'env.ankle_limit_joint_limit_rad',
        'env.ankle_limit_margin_rad',
        'env.ankle_limit_map_dir',
        'env.ankle_limit_log_in_evaluation',
        'env.checkpoint_extra',
        'asset.name',
        'rewards.scales.ankle_limit_projection',
    }
    if group == 'B':
        declared |= {'rewards.target_feet_height', 'rewards.target_feet_height_max'}
    if group == 'C':
        declared |= {'rewards.high_lift_threshold', 'rewards.scales.high_lift_penalty'}
    if group == 'D':
        declared |= {'rewards.high_lift_threshold', 'rewards.scales.high_lift_penalty',
                     'rewards.scales.contact_timing_penalty',
                     'rewards.target_feet_height', 'rewards.target_feet_height_max',
                     'env.step_event_tracking'}
    undeclared = diff - declared
    if undeclared:
        raise ValueError('Undeclared stage-2 config deltas: ' + ', '.join(sorted(undeclared)))
    missing = declared - diff
    if missing:
        raise ValueError('Declared stage-2 deltas did not take effect: ' + ', '.join(sorted(missing)))
    if stage2_ppo.runner.experiment_name != GROUP_EXPERIMENT_NAME[group]:
        raise ValueError('Unexpected stage-2 experiment name')
    if stage2_ppo.runner.max_iterations != BUDGET_BY_GROUP[group]:
        raise ValueError('Stage-2 budget must stay at the registered group budget')
    if r14_ppo is not None:
        base_ppo, stage_ppo = {}, {}
        _leaves(r14_ppo, '', base_ppo)
        _leaves(stage2_ppo, '', stage_ppo)
        ppo_diff = {key for key in set(base_ppo) | set(stage_ppo)
                    if base_ppo.get(key) != stage_ppo.get(key)}
        declared_ppo = {'runner.experiment_name', 'runner.max_iterations'}
        if ppo_diff - declared_ppo:
            raise ValueError('Undeclared stage-2 PPO deltas: '
                             + ', '.join(sorted(ppo_diff - declared_ppo)))
        if declared_ppo - ppo_diff:
            raise ValueError('Declared stage-2 PPO deltas did not take effect: '
                             + ', '.join(sorted(declared_ppo - ppo_diff)))
    return diff


def register_stage2_task(physical, group):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    cfg, ppo = stage2_configs(physical, group)
    r14_cfg, r14_ppo = identified_configs(physical)
    assert_only_declared_deltas(r14_cfg, cfg, ppo, group, r14_ppo)
    assert isclose(cfg.sim.dt * cfg.control.decimation, POLICY_DT, rel_tol=1e-7)
    register_policy_class()
    task_registry.register(TASK, F1Stage2AnkleLimit100HzEnv, cfg, ppo)
    return task_registry