"""Route the pure-forward vx progress bonus to the agreed per-command magnitudes.

F1SpeedTrackingEnv (in the r11 recipe MRO) adds _forward_progress_bonus()
(scale 0.5) inside _reward_tracking_lin_vel for every command with vx above the
stand threshold and |vy| within it, including forward-with-turn. This module
replaces the bonus method itself (the chain's call site stays, so the term is
added exactly once) and re-gates it:
  pure forward  (vx on, |vy| off, wz off): coefficient 1.5
  forward+turn  (vx on, |vy| off, wz on):  coefficient 0.5 (inherited value)
  lateral / stand:                          zero
No _reward_tracking_lin_vel override here: stacking one would call the bonus a
second time (the previous draft double-counted 1.5 -> 3.0).
"""

import torch

from .f1_lateral_swing_direction_100hz import (
    F1LateralSwingDirection100HzCfg,
    F1LateralSwingDirection100HzEnv,
)


class F1ForwardProgress100HzCfg(F1LateralSwingDirection100HzCfg):
    class env(F1LateralSwingDirection100HzCfg.env):
        reward_semantics = 'target_speed_ramp_lateral_swing_forward_progress_v2'

    class rewards(F1LateralSwingDirection100HzCfg.rewards):
        forward_progress_bonus_scale = 1.5
        forward_turn_progress_bonus_scale = 0.5


class F1ForwardProgress100HzEnv(F1LateralSwingDirection100HzEnv):
    def _forward_progress_bonus(self):
        # Replaces F1SpeedTrackingEnv._forward_progress_bonus: same call site
        # (F1SpeedTrackingEnv._reward_tracking_lin_vel), new gate and magnitudes.
        threshold = self.cfg.commands.stand_com_threshold
        pure_forward = ((self.commands[:, 0] > threshold)
                        & (self.commands[:, 1].abs() <= threshold)
                        & (self.commands[:, 2].abs() <= threshold))
        forward_turn = ((self.commands[:, 0] > threshold)
                        & (self.commands[:, 1].abs() <= threshold)
                        & (self.commands[:, 2].abs() > threshold))
        # vx-only error, matching F1LongitudinalProgressEnv (the r13 runtime choice):
        # actual lateral drift must not shrink the forward progress term.
        error = (self.commands[:, 0] - self.base_lin_vel[:, 0]).abs()
        denominator = self.commands[:, 0].clamp(min=threshold)
        progress = (1 - error / denominator).clamp(min=0)
        return torch.where(
            pure_forward,
            self.cfg.rewards.forward_progress_bonus_scale * progress,
            torch.where(forward_turn,
                        self.cfg.rewards.forward_turn_progress_bonus_scale * progress,
                        torch.zeros_like(progress)))