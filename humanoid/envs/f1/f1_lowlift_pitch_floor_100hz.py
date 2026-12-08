"""r20 A group: R18 (cumulative 7500) +1500 with a pure-forward ankle pitch floor.

Owner 2026-12-08 plan: only add a penalty on the measured ankle pitch exceeding
(going below) -0.40 rad during pure-forward commands; the penalty uses
``self.dof_pos`` (actual simulated joint angle), counts stance and swing, and
is gated by the existing pure-forward command mask. Everything else follows the
r18 low-lift recipe: heading off/direct wz, lin_vel_x [0.1,0.4], clearance
window 0.02/0.04, r14 swing reference, raw ankle target into PD (no limiter),
delays and 7 ms ankle torque LPF unchanged; the lateral swing reward stays at
the r18 original weight (no r19 scaling).
"""
from .f1_lowlift_recipe_100hz import (
    F1LowLiftRecipe100HzCfg,
    F1LowLiftRecipe100HzEnv,
    FORWARD_VX_RANGE,
    TARGET_FEET_HEIGHT,
    TARGET_FEET_HEIGHT_MAX,
    recipe_configs,
)

RECIPE = 'lowlift_pitch_floor_100hz'
EXPERIMENT_NAME = 'f1_walk_stage2_100hz_pitch_floor'
ITERATIONS = 1500
ANKLE_PITCH_FLOOR_RAD = -0.40
ANKLE_PITCH_ERROR_SCALE_RAD = 0.05
ANKLE_PITCH_FLOOR_SCALE = -0.5
ANKLE_PITCH_JOINTS = ('left_ankle_pitch_joint', 'right_ankle_pitch_joint')


def pitch_floor_term(pitch, floor_rad=ANKLE_PITCH_FLOOR_RAD,
                     error_scale_rad=ANKLE_PITCH_ERROR_SCALE_RAD):
    """Pure tensor form of the reward's excess term (both feet, no gate, no dt)."""
    excess = (float(floor_rad) - pitch).clamp_min(0.0)
    return (excess / float(error_scale_rad)).sum(dim=1)


class F1LowLiftPitchFloor100HzCfg(F1LowLiftRecipe100HzCfg):
    class env(F1LowLiftRecipe100HzCfg.env):
        recipe = RECIPE

    class rewards(F1LowLiftRecipe100HzCfg.rewards):
        ankle_pitch_floor_rad = ANKLE_PITCH_FLOOR_RAD
        ankle_pitch_error_scale_rad = ANKLE_PITCH_ERROR_SCALE_RAD

        class scales(F1LowLiftRecipe100HzCfg.rewards.scales):
            ankle_pitch_floor = ANKLE_PITCH_FLOOR_SCALE


class F1LowLiftPitchFloor100HzEnv(F1LowLiftRecipe100HzEnv):
    def _init_buffers(self):
        super()._init_buffers()
        names = list(getattr(self, 'dof_names', []) or [])
        if not names:
            from humanoid.f1_contract import ROBOT_CONTRACT
            names = list(ROBOT_CONTRACT['joint_names'])
        missing = [name for name in ANKLE_PITCH_JOINTS if name not in names]
        if missing:
            raise ValueError('Missing ankle pitch joints for the pitch-floor reward: '
                             + ', '.join(missing))
        self.ankle_pitch_indices = [names.index(name) for name in ANKLE_PITCH_JOINTS]

    def _reward_ankle_pitch_floor(self):
        cfg = self.cfg.rewards
        vx, vy, wz = self.commands[:, :3].unbind(dim=1)
        threshold = self.cfg.commands.stand_com_threshold
        pure_forward = (vx > threshold) & (vy.abs() <= threshold) & (wz.abs() <= threshold)
        pitch = self.dof_pos[:, self.ankle_pitch_indices]
        term = pitch_floor_term(pitch, cfg.ankle_pitch_floor_rad,
                                cfg.ankle_pitch_error_scale_rad)
        return term * pure_forward.to(term.dtype)


def pitch_floor_configs(physical):
    return recipe_configs(
        physical,
        cfg_cls=F1LowLiftPitchFloor100HzCfg,
        experiment_name=EXPERIMENT_NAME,
        iterations=ITERATIONS,
        extra_recipe={
            'ankle_pitch_floor': {
                'floor_rad': ANKLE_PITCH_FLOOR_RAD,
                'error_scale_rad': ANKLE_PITCH_ERROR_SCALE_RAD,
                'scale': ANKLE_PITCH_FLOOR_SCALE,
                'gate': 'pure_forward',
                'joints': list(ANKLE_PITCH_JOINTS),
            },
            'parent_iteration': 1500,
            'cumulative_updates': 6000 + 1500 + ITERATIONS,
        })


def assert_pitch_floor_deltas(recipe_cfg, floor_cfg, floor_ppo, recipe_ppo):
    from .f1_stage2_ankle_limit_100hz import _leaves
    base, stage = {}, {}
    _leaves(recipe_cfg, '', base)
    _leaves(floor_cfg, '', stage)
    diff = {key for key in set(base) | set(stage) if base.get(key) != stage.get(key)}
    declared = {'env.recipe', 'env.checkpoint_extra',
                'rewards.ankle_pitch_floor_rad', 'rewards.ankle_pitch_error_scale_rad',
                'rewards.scales.ankle_pitch_floor'}
    undeclared = diff - declared
    if undeclared:
        raise ValueError('Undeclared pitch-floor deltas: ' + ', '.join(sorted(undeclared)))
    missing = declared - diff
    if missing:
        raise ValueError('Declared pitch-floor deltas did not take effect: '
                         + ', '.join(sorted(missing)))
    if floor_ppo.runner.max_iterations != ITERATIONS:
        raise ValueError('Pitch-floor budget must stay at 1500 updates')
    if floor_ppo.runner.experiment_name != EXPERIMENT_NAME:
        raise ValueError('Unexpected pitch-floor experiment name')
    a, b = {}, {}
    _leaves(recipe_ppo, '', a)
    _leaves(floor_ppo, '', b)
    ppo_diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    allowed = {'runner.experiment_name', 'runner.max_iterations'}
    if ppo_diff - allowed:
        raise ValueError('Unexpected pitch-floor PPO deltas: ' + ', '.join(sorted(ppo_diff)))
    if 'runner.experiment_name' not in ppo_diff:
        raise ValueError('Pitch-floor experiment name must differ from the r18 recipe')
    return diff


def register_pitch_floor_task(physical):
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    from .f1_lowlift_recipe_100hz import TASK

    cfg, ppo = pitch_floor_configs(physical)
    recipe_cfg, recipe_ppo = recipe_configs(physical)
    assert_pitch_floor_deltas(recipe_cfg, cfg, ppo, recipe_ppo)
    if cfg.commands.heading_command or cfg.commands.yaw_hold:
        raise ValueError('Pitch-floor recipe requires direct wz commands')
    if list(cfg.commands.ranges.lin_vel_x) != FORWARD_VX_RANGE:
        raise ValueError('Forward sampling must stay at [0.1, 0.4] m/s')
    if (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max) != (
            TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX):
        raise ValueError('Swing window must stay at 0.02/0.04 m')
    register_policy_class()
    task_registry.register(TASK, F1LowLiftPitchFloor100HzEnv, cfg, ppo)
    return task_registry


def assert_reward_contract():
    """Implementation checks from the owner plan (pure tensor, no simulator)."""
    import torch
    p = torch.tensor([[-0.40, -0.40], [-0.45, -0.40], [-0.50, -0.30],
                      [-0.35, -0.60]], dtype=torch.float64)
    term = pitch_floor_term(p)
    assert float(term[0]) == 0.0, 'penalty must be zero at the floor'
    assert float(term[1]) > 0.0 and float(term[2]) > 0.0
    assert float(term[2]) > float(term[1]), 'penalty must grow as pitch gets lower'
    assert float(term[3]) > float(term[2])
    # 0.05 rad below the floor on both feet = 1.0 + 1.0 = 2.0
    both = pitch_floor_term(torch.tensor([[-0.45, -0.45]], dtype=torch.float64))
    assert abs(float(both[0]) - 2.0) < 1e-12
    return True