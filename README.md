# DriveTaskLab

DriveTaskLab 提供两套面向 nuScenes 的自动驾驶感知模型，支持 3D 目标检测、在线矢量建图和语义占用预测。

| 模型 | 推理输入 | 特征提取方式 |
| --- | --- | --- |
| [BEVFormer Pillars](projects/bevformer_pillars/README.md) | 六路相机与激光雷达 | 将相机和点云特征对齐到鸟瞰图（BEV）后融合 |
| [Sparse Camera](projects/sparse_camera/README.md) | 六路相机 | 将稀疏查询点投影到多视角图像上采样 |

## 快速开始

在 Linux x86-64 上准备 Python 3.12、CUDA Toolkit 12.8 和 `uv`，然后在仓库根目录安装依赖。完整的编译环境要求见[环境配置](projects/bevformer_pillars/README.md#运行)。

```bash
uv sync --locked
source .venv/bin/activate
python -m tools list
python -m tools inspect bevformer_pillars temporal
python -m tools inspect sparse_camera mdc610 --cfg-options model.sparse_depth_head=None
```

`list` 列出各项目的配置别名和命令。`inspect` 展示应用参数覆盖后的模型、输出目录、数据处理步骤和评估器。检查配置无需准备数据集或下载权重。

## 训练与评估

在仓库根目录运行命令。按上表中的项目文档准备 nuScenes、地图和相应的占用标签。以下示例使用 Sparse Camera 默认的 20 轮配置。

```bash
export NUSCENES_ROOT="$PWD/data/nuscenes"
export PANOBENCH_OCC_ROOT="$PWD/data/canonical_occ/panobench_nuscenes/vs_0.2"
python -m tools train sparse_camera mdc610 --experiment baseline
python -m tools test sparse_camera mdc610 work_dirs/sparse_camera/baseline/epoch_20.pth --split val
```

- 配置位置可以填写别名或 Python 配置路径。评估修改过任务头的模型时，使用训练目录里保存的配置。
- `--experiment baseline` 按项目隔离输出。中断后，在同一条训练命令末尾加 `--resume`。省略 `--experiment` 会沿用配置中的 `work_dir`，也可以用 `--work-dir` 直接指定路径。
- `python -m tools train bevformer_pillars --help` 和 `python -m tools test sparse_camera --help` 分别列出对应项目的训练和评估参数。

## 仓库导航

| 目录 | 用途 |
| --- | --- |
| [projects/](projects/) | 各项目独立维护模型、配置、任务开关、专用工具和测试 |
| [drivelab/](drivelab/) | 共享 nuScenes 数据处理、几何变换、深度监督、指标、训练和可视化 |
| [tools/](tools/) | 统一命令入口和权重提取工具 |
| [experiments/](experiments/README.md) | 可复现实验的配置和启动脚本 |
| `work_dirs/` | 本地日志、检查点、Trackio 数据和导出文件，Git 忽略此目录 |

[新增项目与旧路径兼容](docs/architecture.md) · [权重提取与 ONNX 验证](docs/deployment.md)

## 测试

```bash
python -m pytest -q
python -m pytest -q tests projects/sparse_camera/tests
```

第一条命令覆盖共享层和全部项目。第二条只跑共享测试和 Sparse Camera。实物样例测试需要 `NUSCENES_DEMO_ROOT` 指向 MMDetection3D 的 nuScenes 示例目录。ONNX 测试需要安装 `deploy` 依赖组。
