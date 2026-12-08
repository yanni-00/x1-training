"""r18 recipe: r14_6000 low-lift continuation (owner 2026-12-07 plan).

From the identified r14 checkpoint, +1500 weights-only updates with:
  * heading_command=False, yaw_hold=False: the policy receives the raw wz command,
    matching the current deployment X mode (no heading controller on the robot);
  * forward sampling narrowed to lin_vel_x=[0.1,0.4] m/s; the existing gait
    schedule already runs explicit pure-forward segments via walk_sagittal
    (vy=0, wz=0), and stand/turn samples are kept;
  * swing clearance window 0.02/0.04 m with cycle_time=0.7 s and the r14 swing
    reference unchanged;
  * r14 PD path with the RAW ankle target entering PD (no ankle workspace
    limiter in training; the parallel map is only used by acceptance replay);
  * r14 rewards/dynamics: forward speed tracking kept, no ankle projection /
    high-lift / contact-timing penalties, no symmetry term; 005 URDF,
    identified PD, 7 ms ankle torque LPF, delays action 5-40 ms / feedback 0-40 ms.
"""

from math import isclose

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
RECIPE = 'lowlift_recipe_100hz'
GOAL_REVISION = 'F1-WALK-100HZ-v2'
ITERATIONS = 1500
EXPERIMENT_NAME = 'f1_walk_stage2_100hz_low_lift_recipe'
FORWARD_VX_RANGE = [0.1, 0.4]
TARGET_FEET_HEIGHT = 0.02
TARGET_FEET_HEIGHT_MAX = 0.04


class F1LowLiftRecipe100HzCfg(F1IdentifiedForwardProgress100HzCfg):
    class env(F1IdentifiedForwardProgress100HzCfg.env):
        goal_revision = GOAL_REVISION
        stage2_warm_start = True           # exempts the generic stage-2 registry guard
        recipe = RECIPE
        sampling_log = True

    class asset(F1IdentifiedForwardProgress100HzCfg.asset):
        name = TASK

    class commands(F1IdentifiedForwardProgress100HzCfg.commands):
        heading_command = False
        yaw_hold = False

        class ranges(F1IdentifiedForwardProgress100HzCfg.commands.ranges):
            lin_vel_x = list(FORWARD_VX_RANGE)

    class rewards(F1IdentifiedForwardProgress100HzCfg.rewards):
        target_feet_height = TARGET_FEET_HEIGHT
        target_feet_height_max = TARGET_FEET_HEIGHT_MAX


class F1LowLiftRecipe100HzEnv(F1ForwardProgress100HzEnv):
    """r14 env with direct wz and an explicit command-sampling audit."""

    def _init_buffers(self):
        super()._init_buffers()
        self.recipe = RECIPE
        # Only valid for the pure-forward gait segments.
        self._sagittal_samples = 0
        self._sagittal_vx_sum = 0.0
        self._sagittal_vx_min = float('inf')
        self._sagittal_vx_max = -float('inf')
        self._sagittal_nonzero_side = 0
        self._last_sampling_report = -1
        self._sampling_log_interval = int(getattr(self.cfg.env, 'sampling_log_interval', 500))

    def _resample_walk_sagittal_command(self, env_ids):
        super()._resample_walk_sagittal_command(env_ids)
        if len(env_ids) == 0:
            return
        import torch
        # The inherited chain pins the pure-forward target at a constant 0.4 m/s
        # (F1SagittalTargetEnv); the recipe samples the whole [0.1, 0.4] range.
        low, high = self.command_ranges['lin_vel_x'][0], self.command_ranges['lin_vel_x'][1]
        self.commands[env_ids, 0] = (torch.rand(len(env_ids), device=self.device)
                                     * (high - low) + low)
        self.commands[env_ids, 1] = 0.0
        self.commands[env_ids, 2] = 0.0
        vx = self.commands[env_ids, 0]
        vy = self.commands[env_ids, 1]
        wz = self.commands[env_ids, 2]
        self._sagittal_samples += int(len(env_ids))
        self._sagittal_vx_sum += float(vx.sum().item())
        self._sagittal_vx_min = min(self._sagittal_vx_min, float(vx.min().item()))
        self._sagittal_vx_max = max(self._sagittal_vx_max, float(vx.max().item()))
        self._sagittal_nonzero_side += int(((vy.abs() > 0) | (wz.abs() > 0)).sum().item())

    def compute_observations(self):
        super().compute_observations()
        step = int(self.common_step_counter)
        if step > 0 and step % self._sampling_log_interval == 0 and step != self._last_sampling_report:
            self._last_sampling_report = step
            mean_vx = (self._sagittal_vx_sum / self._sagittal_samples
                       if self._sagittal_samples else float('nan'))
            print('[F1 recipe sampling] sagittal=%d vx_mean=%.4f vx_min=%.4f vx_max=%.4f '
                  'nonzero_vy_wz=%d heading=%s yaw_hold=%s window=(%.3f,%.3f)'
                  % (self._sagittal_samples, mean_vx, self._sagittal_vx_min,
                     self._sagittal_vx_max, self._sagittal_nonzero_side,
                     self.cfg.commands.heading_command, self.cfg.commands.yaw_hold,
                     self.cfg.rewards.target_feet_height,
                     self.cfg.rewards.target_feet_height_max), flush=True)


def recipe_configs(physical, cfg_cls=None, experiment_name=EXPERIMENT_NAME,
                   iterations=ITERATIONS, extra_recipe=None):
    if physical.get('profile') != PROFILE:
        raise ValueError('Expected the dedicated identified 100 Hz training profile')
    cfg = (cfg_cls or F1LowLiftRecipe100HzCfg)()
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
    ppo.runner.experiment_name = experiment_name
    cfg.env.checkpoint_extra = {
        'recipe': getattr(cfg.env, 'recipe', RECIPE),
        'heading_command': False,
        'yaw_hold': False,
        'forward_vx_range': list(FORWARD_VX_RANGE),
        'swing_foot_window': [cfg.rewards.target_feet_height,
                              cfg.rewards.target_feet_height_max],
        'cycle_time_s': cfg.rewards.cycle_time,
        'ankle_limiter': 'disabled_in_training',
        'budget_updates': iterations,
    }
    if extra_recipe:
        cfg.env.checkpoint_extra.update(extra_recipe)
    return cfg, ppo


def assert_recipe_deltas(r14_cfg, recipe_cfg, recipe_ppo, r14_ppo=None):
    from .f1_stage2_ankle_limit_100hz import _leaves
    base, stage = {}, {}
    _leaves(r14_cfg, '', base)
    _leaves(recipe_cfg, '', stage)
    diff = {key for key in set(base) | set(stage) if base.get(key) != stage.get(key)}
    declared = {
        'asset.name', 'env.goal_revision', 'env.stage2_warm_start', 'env.recipe',
        'env.sampling_log', 'env.checkpoint_extra',
        'commands.heading_command', 'commands.ranges.lin_vel_x',
        'rewards.target_feet_height', 'rewards.target_feet_height_max',
    }
    undeclared = diff - declared
    if undeclared:
        raise ValueError('Undeclared recipe config deltas: ' + ', '.join(sorted(undeclared)))
    missing = declared - diff
    if missing:
        raise ValueError('Declared recipe deltas did not take effect: ' + ', '.join(sorted(missing)))
    if recipe_ppo.runner.max_iterations != ITERATIONS:
        raise ValueError('Recipe budget must stay at 1500 updates')
    if recipe_ppo.runner.experiment_name != EXPERIMENT_NAME:
        raise ValueError('Unexpected recipe experiment name')
    if r14_ppo is not None:
        a, b = {}, {}
        _leaves(r14_ppo, '', a)
        _leaves(recipe_ppo, '', b)
        ppo_diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        allowed = {'runner.experiment_name', 'runner.max_iterations'}
        if ppo_diff - allowed or allowed - ppo_diff:
            raise ValueError('Unexpected recipe PPO deltas: ' + ', '.join(sorted(ppo_diff)))
    return diff


def register_recipe_task(physical):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry

    cfg, ppo = recipe_configs(physical)
    r14_cfg, r14_ppo = identified_configs(physical)
    assert_recipe_deltas(r14_cfg, cfg, ppo, r14_ppo)
    assert isclose(cfg.sim.dt * cfg.control.decimation, POLICY_DT, rel_tol=1e-7)
    if cfg.commands.heading_command or cfg.commands.yaw_hold:
        raise ValueError('Recipe requires direct wz commands (heading/yaw_hold off)')
    register_policy_class()
    task_registry.register(TASK, F1LowLiftRecipe100HzEnv, cfg, ppo)
    return task_registry