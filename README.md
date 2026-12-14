# DriveTaskLab

DriveTaskLab 提供两套面向 nuScenes 的自动驾驶感知模型，支持 3D 目标检测、在线矢量建图和语义占用预测。

| 模型 | 推理输入 | 特征提取方式 |
| --- | --- | --- |
| [BEVFormer Pillars](projects/bevformer_pillars/README.md) | 六路相机与激光雷达 | 将相机和点云特征对齐到鸟瞰图（BEV）后融合 |
| [Sparse Camera](projects/sparse_camera/README.md) | 六路相机 | 将稀疏查询点投影到多视角图像上采样 |

## 运行

在 Linux x86-64 上准备 Python 3.12、CUDA Toolkit 12.8 和 `uv`，然后在仓库根目录安装依赖。完整的编译环境要求见[环境配置](projects/bevformer_pillars/README.md#运行)。

```bash
uv sync --locked
```

按上表中的模型文档准备数据并选择训练配置。两个模块共用 Python 环境，可以分别运行测试。

```bash
uv run --no-sync python -m pytest -q projects/bevformer_pillars/tests
uv run --no-sync python -m pytest -q projects/sparse_camera/tests
```
