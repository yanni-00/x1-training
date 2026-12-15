# F1-29DOF SuperMimic Slow Walk (`exp_002` — V0 Base)

基于已验证的 `SuperMimic-GenCoord-F1`（`mjlab` + `mujoco-warp` GPU 1024 并行）基座构建，聚焦 `0–0.4 m/s` 自然慢走与连续 `(vx, vy, wz)` 控速（真机手柄 `vy=0`）。

## V0 配置摘要

| 项 | 配置 | 来源 |
|---|---|---|
| 任务与仿真 | `SuperMimic-GenCoord-F1`，`mjlab` GPU `1024` envs，50 Hz | `supermimic/tasks/__init__.py` |
| 物理与执行器 | 下肢真机辨识 PD/armature/摩擦/阻尼；上身腰 `120/8`、肩肘 `35/2`、腕 `20/1`；分关节 `action_scale` + 线性 Decoder | `mjlab_research/.../f1_constants.py` |
| 观测与部署接口 | `base_link` IMU（真机前胸经腰部反算）+ `proprio` 5 帧历史 + `(vx, vy, wz)` 3 维指令 | `supermimic/tasks/env_cfgs.py` |
| 训练任务配比 | `SM_MIX_MOTION=0.5`、`SM_MIX_VELOCITY=0.5` 联合训练，共享 Decoder | `cloud/start_train.sh` |
| 慢走速度档位 | `SM_VEL_RANGE=f1_slow`：`vx [-0.25, 0.70]`、`vy [-0.45, 0.45]`、`wz [-2.50, 2.50]`、噪声 `(0.03, 0.02, 0.08)`、静止帧严格置零 | `supermimic/tasks/task_spec.py` |
| 训练数据集 | `datasets/f1_slow_walk_v1/packed/`（28 段 / 24 源 / 5,054 帧 / 101.08 s / 4.91% 静止帧，1.37 MB） | `tools/pack_slow_walk_audit.py` |
| 验证数据集 | `datasets/f1_slow_walk_v1/packed_val/`（25 段 / 24 源 / 4,525 帧 / 90.50 s，不参与训练） | `tools/pack_slow_walk_audit.py` |

## GM 云端运行命令

- 算力：`ESKU000001`（1×4090D 24 GB）
- 镜像：`BJX00000119`（Ubuntu 24.04，**勿用 Isaac Gym 旧镜像**）
- 主代码：`supermimic/src/supermimic/scripts/train.py`

```bash
# 1. V0 冷启动 200 轮冒烟（含 uv 装 Python 3.13 + mujoco-warp + F1 preflight）
gm-run bash cloud/start_train.sh --smoke

# 2. V0 正式基线训练（20k–30k 轮，每 2000 轮保存 checkpoint 并自动导出 ONNX）
gm-run bash cloud/start_train.sh --num-envs 1024 --iters 30000 --save-interval 2000
```

## 后续 V1 演进预留

在 V0 基线跑通并完成 `0.0 / 0.1 / 0.2 / 0.3 / 0.4 m/s` 扫速与原地转向评估后，在 V0 权重基础上新增慢走微调插件（仿 `supermimic/f46.py`）：
1. 摆动脚净空 / 防拖地 / 支撑滑移（前进门控降至 `0.08 m/s` 及原地转向覆盖）；
2. 静立腰姿与零速稳态约束 `S` + 髋膝过载惩罚 `L`；
3. 面向 `0–0.4 m/s` 的四类分层采样，以及按需补充轻量低速速度跟踪补偿。
