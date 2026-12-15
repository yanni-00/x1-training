"""Nominal BM leg dynamics. MuJoCo integrates the upper body passive terms."""
import numpy as np
import torch


class LegDrive:
    def __init__(self, profile, names, ws, dt):
        rows = profile['legs']
        self.ids = np.array([names.index(n) for n in rows])
        self.B = np.array([r['passive'] + r['viscous'] for r in rows.values()])
        self.Fc = np.array([r['coulomb'] for r in rows.values()])
        self.smooth = profile['smooth_vel']
        delivery = profile['delivery']
        self.ankles = np.array([[names.index(f'{s}_ankle_{axis}_joint')
                                for axis in ('pitch','roll')] for s in ('left','right')])
        assert {names[i] for i in self.ankles.flat} == set(delivery['joint_names'])
        self.bound = delivery['parallel_motor_torque_limit_nm']
        self.alpha = -np.expm1(-dt / delivery['tau_s'])
        self.filtered = np.zeros(self.ankles.shape)
        self.device, self.dtype = ws.device, ws.dtype
        self._geometry = ws._geometry
        self._rotate, self._inverse_position = ws._rotate, ws._inverse_position

    def torque(self, q, dq, pd, limit):
        self.filtered += self.alpha * (pd[self.ankles] - self.filtered)
        for side, ids, cmd in zip(('left','right'), self.ankles, self.filtered):
            pd[ids] = self.limit_motor_torque(torch.from_numpy(q[ids][None]),
                torch.from_numpy(cmd[None]), side, self.bound)[0].numpy()
        tau = pd.clip(-limit, limit)
        v = dq[self.ids]
        tau[self.ids] -= self.B * v + self.Fc * np.tanh(v / self.smooth)
        return tau.clip(-limit, limit)

    # From beyondmimic-f1/training/source/f1_beyondmimic/f1_beyondmimic/utils/ankle_workspace.py
    def jacobian(self, q: torch.Tensor, side: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form motor-to-joint Jacobian J = dm/dq, shape (N, 2, 2), and validity mask (N,)."""
        q64 = q.to(device=self.device, dtype=self.dtype)
        finite = torch.isfinite(q64).all(dim=-1)
        safe = torch.where(finite.unsqueeze(-1), q64, torch.zeros_like(q64))
        motor, ok_ik = self._inverse_position(side, safe)
        geometry = self._geometry[side]
        p = self._rotate(geometry[:, 3:6], safe)
        c5, s5 = torch.cos(safe[:, 0]).unsqueeze(-1), torch.sin(safe[:, 0]).unsqueeze(-1)
        c6, s6 = torch.cos(safe[:, 1]).unsqueeze(-1), torch.sin(safe[:, 1]).unsqueeze(-1)
        f1, f2 = geometry[:, 4].unsqueeze(0), geometry[:, 5].unsqueeze(0)
        yr = c6 * f1 - s6 * f2
        zr = s6 * f1 + c6 * f2
        theta = geometry[:, 8] + geometry[:, 10] * motor
        radius = geometry[:, 6]
        direction = geometry[:, 10]
        crank_x = geometry[:, 0].unsqueeze(0).expand_as(theta)
        crank_y = geometry[:, 1].unsqueeze(0) - radius.unsqueeze(0) * torch.sin(theta)
        crank_z = geometry[:, 2].unsqueeze(0) + radius.unsqueeze(0) * torch.cos(theta)
        dx = p[..., 0] - crank_x
        dy = p[..., 1] - crank_y
        dz = p[..., 2] - crank_z
        cm_y = -direction.unsqueeze(0) * radius.unsqueeze(0) * torch.cos(theta)
        cm_z = -direction.unsqueeze(0) * radius.unsqueeze(0) * torch.sin(theta)
        denom = dy * cm_y + dz * cm_z
        crank_scale = geometry[:, 7] * radius
        ok_denom = denom.abs() > 1e-6 * crank_scale.unsqueeze(0)
        safe_denom = torch.where(ok_denom, denom, torch.ones_like(denom))
        # dp/dpitch = [p_z, 0, -p_x], dp/droll = [s5*yr, -zr, c5*yr]
        num_p = p[..., 2] * dx - p[..., 0] * dz
        num_r = (s5 * yr) * dx - zr * dy + (c5 * yr) * dz
        jac = torch.stack((num_p / safe_denom, num_r / safe_denom), dim=-1)  # (N, 2, 2)
        det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
        max_abs = jac.abs().amax(dim=(-2, -1)).clamp_min(1e-12)
        ok_det = det.abs() > 1e-6 * (max_abs ** 2)
        ok = finite & ok_ik & ok_denom.all(dim=-1) & ok_det
        return jac, ok

    def limit_motor_torque(
        self,
        q: torch.Tensor,
        joint_torque: torch.Tensor,
        side: str,
        max_motor_torque_nm: float,
    ) -> torch.Tensor:
        """Project joint torque (pitch, roll) through J^T clip(J^{-T} tau, +-max_motor_torque_nm)."""
        if max_motor_torque_nm <= 0 or not np.isfinite(max_motor_torque_nm):
            raise ValueError("Invalid ankle motor torque limit")
        tau64 = joint_torque.to(device=self.device, dtype=self.dtype)
        jac, ok = self.jacobian(q, side)
        jt = jac.transpose(-1, -2)
        det = jt[:, 0, 0] * jt[:, 1, 1] - jt[:, 0, 1] * jt[:, 1, 0]
        safe_det = torch.where(ok, det, torch.ones_like(det))
        # Explicit 2x2 inverse of J^T to avoid batched LU failures on degenerate entries.
        inv00 = jt[:, 1, 1] / safe_det
        inv01 = -jt[:, 0, 1] / safe_det
        inv10 = -jt[:, 1, 0] / safe_det
        inv11 = jt[:, 0, 0] / safe_det
        tau_m0 = inv00 * tau64[:, 0] + inv01 * tau64[:, 1]
        tau_m1 = inv10 * tau64[:, 0] + inv11 * tau64[:, 1]
        bound = float(max_motor_torque_nm)
        tau_m0 = tau_m0.clamp(-bound, bound)
        tau_m1 = tau_m1.clamp(-bound, bound)
        out0 = jt[:, 0, 0] * tau_m0 + jt[:, 0, 1] * tau_m1
        out1 = jt[:, 1, 0] * tau_m0 + jt[:, 1, 1] * tau_m1
        limited = torch.stack((out0, out1), dim=-1)
        result = torch.where(ok.unsqueeze(-1), limited, tau64)
        return result.to(device=joint_torque.device, dtype=joint_torque.dtype)
