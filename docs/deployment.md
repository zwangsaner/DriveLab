# 权重提取与 ONNX 验证

在仓库根目录执行命令。两个项目都可提取模型参数。整图导出和分模块验证目前支持 Sparse Camera，运行 `python -m tools list` 可以查看每个项目提供的命令。

## 提取模型参数

```bash
python -m tools.deployment.weights work_dirs/sparse_camera/baseline/epoch_20.pth \
    work_dirs/deploy/camera_weights.pth
```

[提取工具](../tools/deployment/weights.py)在 CPU 上读取 MMEngine 检查点或已有的参数字典，只保存张量。输出文件已存在时会终止。续训仍需要包含优化器和调度器状态的原始检查点。

## 验证 Sparse Camera

先安装部署依赖。以下两个命令使用合成输入，可以离线验证整图转换和各模块的数值一致性。

```bash
uv sync --locked --group deploy
source .venv/bin/activate
python -m tools export sparse_camera work_dirs/deploy/smoke.onnx --smoke
python -m tools probe sparse_camera work_dirs/deploy/probes --depth 18
```

`--smoke` 使用随机初始化的模型，跳过预训练权重和位置先验。`probe` 分别导出编码器、投影采样、注意力和占用块预测等子图。指定 `--encoder-only` 可以只导出编码器。

使用训练好的三任务模型时，指定与权重匹配的配置文件。默认使用 [mdc610 配置](../projects/sparse_camera/configs/sparse_camera_r50_mdc610.py)。

```bash
python -m tools export sparse_camera work_dirs/deploy/camera.onnx \
    --config projects/sparse_camera/configs/sparse_camera_r50_mdc610.py \
    --checkpoint work_dirs/deploy/camera_weights.pth
```

## 输入、输出和校验

[整图入口](../projects/sparse_camera/tools/export_sparse_camera.py)导出批量大小为 1 的静态图，要求检测、矢量地图和占用三个头全部启用。默认配置下的输入如下。

| 输入 | 形状 | 内容 |
| --- | --- | --- |
| `images` | 6 × 3 × 256 × 704 | 按训练预处理归一化的六路 RGB 图像 |
| `projection` | 6 × 3 × 4 | 从当前自车坐标系投影至当前图像的矩阵 |
| `previous_p4` | 6 × 128 × 16 × 44 | 同场景历史帧的特征 |
| `previous_projection` | 6 × 3 × 4 | 已补偿自车运动的历史帧投影矩阵 |

图输出包含检测框、分类和质量分数，地图分类和折线坐标，占用块中心、存在分数和类别，以及下帧需要的 `next_p4`。历史帧的对齐和输出解码分别见 [aligned_projection 和 decode_deploy](../projects/sparse_camera/models/sparse_camera.py)。

[公共验证函数](../drivelab/deployment/onnx.py)使用 ONNX opset 17，执行模型检查，再用 ONNX Runtime 的 CPU 后端与 PyTorch 逐项对比。整图浮点输出的相对和绝对容差均为 `2e-4`，`block_labels` 允许的类别不一致比例上限为 `1e-4`。模型精度需要在数据集上单独评估，MDC 610 时延需要实板测量。
