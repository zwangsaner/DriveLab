# 历史实验

这里保存可复现的配置和启动脚本。旧实验的权重和日志继续留在 `work_dirs/`，无需搬动。运行以下命令可先核对输入检查点、输出目录与任务设置。

```bash
python -m tools inspect bevformer_pillars calibrated
python -m tools inspect bevformer_pillars to6000
```

以下路径均相对于仓库的 `work_dirs/`，实际运行前需准备[原实验数据](../projects/bevformer_pillars/README.md#panobench-nuscenes-02-m-联合训练driving-9-类)和对应的检查点。

| 配置别名 | 用途 | 输入检查点 |
| --- | --- | --- |
| [weighted](panobench_metric_finetune_20261202/panobench_weighted.py) | 加权微调 | `panobench_rms_finetune_20261201/rms256/joint/iter_4000.pth` |
| [calibrated](panobench_metric_finetune_20261202/panobench_calibrated.py) | 校准后验证 | `panobench_metric_finetune_20261202/occ_calibrated.pth` |
| [to4000](panobench_occ_lovasz_resume_20261203/to4000.py) | 续训至第 4000 步 | `panobench_occ_head_ab_20261203/ce_lovasz/iter_2000.pth` |
| [to6000](panobench_occ_lovasz_resume_20261203/to6000.py) | 续训至第 6000 步 | `panobench_occ_lovasz_resume_20261203/to4000/iter_4000.pth` |

使用下列命令分别启动实验。续训脚本默认按顺序完成两段训练。原脚本沿用历史输出目录，重跑会重写其中的 `console.log`。如果只想尝试新参数，使用统一入口并指定新的 `--experiment` 名称。

```bash
bash experiments/panobench_metric_finetune_20261202/run_weighted.sh
bash experiments/panobench_metric_finetune_20261202/run_calibrated_validation.sh val
bash experiments/panobench_occ_lovasz_resume_20261203/run_continue.sh
```

脚本默认使用仓库的 `.venv/bin/python`，可通过 `UV_PROJECT_ENVIRONMENT` 指定其他环境目录。离线导入指标默认使用同一个 Python，另设 `TRACKIO_PYTHON` 可切换到专用解释器，设为空字符串可跳过导入。
