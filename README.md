# F1 独立训练代码

本地在本目录运行打包脚本。输出为新目录，包含代码、参考数据、踝地图、MJCF 和运行依赖清单。请按项目的数据管理要求传输整个目录。原工作区需保留 SSOT、F1_high 和审计文件。

    python -B bundle.py F1_cloud

云端进入 F1_cloud。先安装与设备匹配的 PyTorch，再安装其余依赖。以下为 Bash 命令，A_ITERS 和 B_ITERS 由训练平台指定，每轮采集一个回合。输出目录须不存在。

    python -m pip install -r requirements.txt
    python train.py check --device cpu
    python train.py A --iterations "$A_ITERS" --out stage_a
    python train.py eval --checkpoint stage_a/latest.pt --part train --out a_train
    python train.py eval --checkpoint stage_a/latest.pt --out a_val

确认基座通过评审后再运行 B。代码未自动执行放行判断。

    python train.py B --checkpoint stage_a/latest.pt --iterations "$B_ITERS" --out stage_b
    python train.py eval --checkpoint stage_b/latest.pt --out b_val
    python train.py export --checkpoint stage_b/latest.pt --out exported

续训在同阶段命令中加入 --resume --checkpoint 路径，使用新输出目录，回放池重新采集。--contrast 切换风格对照，A/B 保持一致。--settings 指定配置副本。部署网络读取按时间正序的 history 和当前 cmd，输出原始动作，需配合 contract.json 与训练时相同的处理。

这是原生 MuJoCo 串行采样、PyTorch 可微世界模型的独立实现。未接入 mjlab GPU 并行采样。使用 Adam、固定名义物理、固定观测尺度、简化目标与跟踪奖励。settings.json 是可修改的试跑设定，未标定。碰撞使用凸包与地面，尚无自碰撞、实测转子惯量、延时和域随机化。评估只提供基础指标与轨迹。未完成云端整链验证，不能直接上机。