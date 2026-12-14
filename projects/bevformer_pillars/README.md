# BEVFormer V2 + PointPillars 检测、矢量建图与语义占用预测

本项目把 BEVFormer V2 的透视监督、两阶段检测和时序融合接入 PointPillars 融合网络。TransFusion、MapTRv2 和 FlashOCC 共享同一次 BEV 特征提取。ResNet-50 从六路图像提取 C3、C4、C5 特征，步长依次为 8、16、32，输入 FPN 的通道数依次为 512、1024、2048。相机空间编码器将 BEV 格子在四个高度上投影到可见相机，再用可变形注意力采样。点云输入包含 nuScenes 当前关键帧和最多九个历史 sweep。[相机主干配置](configs/_base_/bevformer_pillars.py) · [BEVFormer V2 论文](https://openaccess.thecvf.com/content/CVPR2023/html/Yang_BEVFormer_v2_Adapting_Modern_Image_Backbones_to_Birds-Eye-View_Recognition_via_CVPR_2023_paper.html)

点云编码和融合采用 ADLab BEVFusion 的 PointPillars 结构。分柱后用定长的两层 `HardVFE` 编码，点云独立经过三阶段 SECOND 和 SECONDFPN。两路 BEV 拼接后依次经过卷积、SE 通道门控和一个残差块，各任务头共享 256 通道的输出。[ADLab PointPillars 配置](https://github.com/ADLab-AutoDrive/BEVFusion/blob/main/configs/bevfusion/bevf_pp_2x8_1x_nusc.py) · [本项目模型配置](configs/_base_/bevformer_pillars.py)

启用检测后，透视头用投影到图像上的 nuScenes 3D 框监督类别、中心、深度、尺寸和投影朝向。它将高置信度中心反投影到共享自车系，默认在 TransFusion 的 200 个查询中提供最多 50 个候选。其余查询来自 BEV 热力图，透视候选不足时用 BEV 查询补齐。推理直接从图像特征生成候选。单尺度和 PanoBench 配置逐帧生成相机 BEV，时序配置额外融合历史相机 BEV。[透视检测头](models/heads/perspective_head.py) · [TransFusion 查询](models/heads/detection_head.py)

共享 BEV 使用 `LIDAR_TOP` 关键帧采集时刻的车体坐标系。原点取 nuScenes 车体参考原点，X 向前、Y 向左、Z 向上。传感器编码高度范围在默认 nuScenes 配置中为 `[-1, 5.4) m`，在 PanoBench 配置中为 `[-2, 5.4) m`。点云、检测框、地图和 Occ 均以此帧为准。六路相机各用自身曝光时刻的位姿投影，输入顺序按 BEVFormer 的相机嵌入排列。样本元信息中的 `bev_reference_sensor` 为 `LIDAR_TOP`，`timestamp` 为该关键帧的时间戳。[坐标变换](datasets/transforms.py) · [数据配置](configs/_base_/nuscenes_data.py)

## 代码入口

| 要修改的内容 | 对应文件 |
| --- | --- |
| 检测范围、柱宽、BEV 分辨率与轴顺序 | [网格配置](configs/bev_grid.py) · [格心与索引](geometry/grid.py) · [占用裁剪范围](geometry/occ_grid.py) |
| 模型组装、模态融合和预训练权重 | [公共模型配置](configs/_base_/bevformer_pillars.py) · [融合网络](models/detector.py) · [时序融合网络](models/temporal_detector.py) · [分支权重加载](models/pretrained.py) |
| 相机和点云 BEV 编码器 | [相机投影与编码](models/encoders/view_transform.py) · [历史 BEV 对齐](models/encoders/temporal_attention.py) · [PointPillars](models/encoders/pillar.py) |
| 检测、矢量建图和占用任务头 | [透视检测头](models/heads/perspective_head.py) · [TransFusion](models/heads/detection_head.py) · [MapTRv2](models/heads/map_head.py) · [FlashOCC](models/heads/occ_head.py) |
| 数据集、增强和训练标注 | [数据配置](configs/_base_/nuscenes_data.py) · [nuScenes 帧配对](datasets/nuscenes.py) · [传感器增强](datasets/transforms.py) · [地图标注](datasets/map_data.py) · [占用标注](datasets/occ_data.py) |
| 验证与测试指标 | [自车系检测框导出](evaluation/detection_metric.py) · [矢量地图 AP](evaluation/map_metric.py) · [占用 IoU](evaluation/occ_metric.py) |
| 任务开关、训练调度和检查点 | [按启用的任务选择监督与评估器](engine/task_runner.py) · [训练配置](configs/_base_/runtime.py) |

配置从 `projects.bevformer_pillars` 的 `models` 和 `datasets` 子包直接导入项目组件。[模块入口](__init__.py)

## 运行

在仓库根目录运行 `python -m tools list bevformer_pillars` 查看配置别名，运行 `python -m tools inspect bevformer_pillars single_scale` 查看数据流程和评估器。下文的项目入口仍可直接使用。[统一训练命令](../../README.md#训练与评估) · [历史实验](../../experiments/README.md)

配置采用 MMEngine 纯 Python 写法。在 IDE 中将解释器指向仓库根目录的 `.venv/bin/python`，可从 `type=ResNet`、`type=HardVFE` 或 `type=SingleFrameBEVFormer` 跳转到实现。默认构建 MMDetection 的 ResNet-50，所有阶段参与训练，BatchNorm 在训练时更新运行统计量。[单尺度配置](configs/bevformer_pillars_r50_nuscenes_single_scale.py) · [时序配置](configs/bevformer_pillars_r50_nuscenes_temporal.py)

`uv` 使用系统 Python 3.12 创建 `.venv`。项目使用 PyTorch 2.7.1（CUDA 12.8）、MMEngine 0.11.0rc3、MMDetection3D 1.4.0 和 MMDetection 3.3.0。MMEngine 的候选版包含 Python 3.12 配置解析修复。MMDetection3D 和 MMDetection 要求 `mmcv<2.2.0`，因此使用 MMCV 2.1.0。[MMEngine 配置修复](https://github.com/open-mmlab/mmengine/pull/1669) · [版本兼容表](https://mmdetection3d.readthedocs.io/en/latest/notes/faq.html)

`uv.lock` 将 MMDetection3D 固定到项目 fork 的 `3232ff56` 提交，包含点云读取、多帧对齐、类别采样和图像填充尺寸修复。`uv sync --locked` 从该提交构建并安装依赖。[MMDetection3D 修复提交](https://github.com/zwangsaner/mmdetection3d/commit/3232ff562063e3f4a16d62dc792aa0f4526d7670)

在 Linux x86-64 上准备系统 Python 3.12 及开发头文件、`uv`、C++ 编译器和 CUDA Toolkit 12.8。获取源码后，在仓库根目录执行以下命令。`pyproject.toml` 通过 `package = false` 将 DriveTaskLab 设为源码项目，`uv sync --locked` 只同步依赖。首次构建 MMCV 的 CUDA 算子时，默认目标架构为 RTX 4090 对应的 `8.9`。项目组件和迁入的 BEVFusion 组件从仓库源码加载。[BEVFusion 代码来源](NOTICE)

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MAX_JOBS="${MAX_JOBS:-4}"
uv sync --locked
```

需要单独环境时，将 `UV_PROJECT_ENVIRONMENT` 设为新的绝对路径，并在安装和运行时使用同一个值。下文用 `uv run --no-sync` 使用准备好的依赖环境，通过 `python -m` 从仓库根目录加载 `projects.bevformer_pillars`。源码修改在下次启动时生效。

在仓库根目录执行下面的命令。将 `NUSCENES_ROOT` 设为包含 `samples/`、`sweeps/`、`nuscenes_infos_train.pkl`、`nuscenes_infos_val.pkl` 和评估元数据的数据目录。三任务训练还需要地图文件 `maps/expansion` 和 Occ3D 标注。标注默认从 `$NUSCENES_ROOT/gts` 读取，也可用 `OCC3D_ROOT` 指定目录。[nuScenes 数据准备](https://mmdetection3d.readthedocs.io/en/latest/advanced_guides/datasets/nuscenes.html)

```bash
export NUSCENES_ROOT=/absolute/path/to/nuscenes

config=projects/bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_single_scale.py
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config"
uv run --no-sync python -m projects.bevformer_pillars.tools.test "$config" /absolute/path/to/checkpoint.pth
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config" \
  --work-dir /absolute/path/to/existing_run --resume
```

两个入口都直接用 `BEVTaskRunner.from_cfg()` 构建 MMEngine Runner，支持项目配置和保存的实验快照。使用 `--resume` 恢复工作目录中最近的检查点，或使用 `--resume /path/to/checkpoint.pth` 指定续训起点。测试通过位置参数指定检查点。使用 `--show` 或 `--show-dir` 时，在配置中提供 `default_hooks.visualization` 并传入 `--task`。`--tta` 使用配置中的 `tta_model` 和 `tta_pipeline`。[训练入口](tools/train.py) · [测试入口](tools/test.py)

单尺度配置默认每卡一个样本，训练 20 个 epoch。默认加载 BEVFormer-tiny 和 CenterPoint-Pillar 分支权重。离线训练可[指定本地检查点](#从-bevformer-和-pointpillars-检查点初始化)。

ResNet-50 训练默认写入 `work_dirs/bevformerv2_pillars_r50_*`。从 DLA-34 整模检查点迁移时，用 `--cfg-options load_from=/path/to/dla34.pth` 加载匹配的参数并新建优化器。ResNet-50 使用新配置指定的预训练权重，FPN 中输入通道变化的卷积重新初始化。续训原 DLA-34 实验时请使用原配置和工作目录。

## 按任务选择模型头

下表中的配置可直接传给 `train.py` 或 `test.py`。公共模型、网格和 nuScenes 数据参数通过继承复用。[公共模型配置](configs/_base_/bevformer_pillars.py) · [数据参数](configs/_base_/nuscenes_data.py)

| 任务 | 训练和测试配置 |
| --- | --- |
| 目标检测 | [head_transfusion.py](configs/head_transfusion.py) |
| 矢量建图 | [head_maptrv2.py](configs/head_maptrv2.py) |
| 语义占用 | [head_flashocc.py](configs/head_flashocc.py) |
| 语义占用、目标检测 | [bevformer_pillars_r50_nuscenes_occ_detect.py](configs/bevformer_pillars_r50_nuscenes_occ_detect.py) |
| 语义占用、目标检测、矢量建图 | [bevformer_pillars_r50_nuscenes_single_scale.py](configs/bevformer_pillars_r50_nuscenes_single_scale.py) |
| 时序三任务 | [bevformer_pillars_r50_nuscenes_temporal.py](configs/bevformer_pillars_r50_nuscenes_temporal.py) |
| PanoBench 三任务，9 类占用 | [bevformer_pillars_r50_panobench_nuscenes_02m_driving.py](configs/bevformer_pillars_r50_panobench_nuscenes_02m_driving.py) |

所有入口都使用 ResNet-50 和 256 通道融合层。检测或建图单任务默认使用 ImageNet 初始化相机主干。含占用头的配置默认加载 BEVFormer-tiny 和 CenterPoint-Pillar 分支权重。每次前向生成一份共享 BEV，供所有启用的任务头读取。[融合前向](models/detector.py)

```bash
config=projects/bevformer_pillars/configs/head_flashocc.py
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config"
uv run --no-sync python -m projects.bevformer_pillars.tools.test "$config" /absolute/path/to/checkpoint.pth
```

仅训练检测和地图时，使用单尺度三任务配置加 `--cfg-options enable_occ=False`，无需提供占用标注。也可以把相应的模型头设为 `None`，三项都关闭时训练入口直接跳过优化。

`BEVTaskRunner` 在解析 Python 继承和命令行覆盖后，按实际启用的头选择标注加载器、采样和评估器。仅做地图或占用时，训练数据可以没有 `instances`，空框帧也可用于监督。程序内可直接使用 `BEVTaskRunner.from_cfg(cfg)`。测试和部署的模型前向都只读取传感器，评估器按需读取对应真值。[任务选择实现](engine/task_runner.py)

项目自定义组件和迁入的 BEVFusion 组件直接注册到 `mmengine.registry`。新配置以 `mmengine` 为默认作用域。自定义相机 BEV 编码器、透视检测头、地图头与占用头使用 `BaseModule`，训练入口和自定义指标分别使用 MMEngine 的 `Runner` 和 `BaseMetric`。自定义变换沿用 MMCV 的 `BaseTransform` 或相应的 3D 变换基类。[运行配置](configs/_base_/runtime.py) · [相机编码器](models/encoders/view_transform.py)

TransFusion 复用 MMDetection 的解码层基类、匹配结果、伪采样器、损失和分类匹配代价。项目的 3D 匹配逻辑使用 MMDetection3D 的 IoU 计算和 SciPy 的匈牙利求解。检测配置分别用 `mmdet` 和 `mmdet3d` 作用域引用上游组件。[检测头配置](configs/head_transfusion.py) · [3D 匹配](models/heads/transfusion_boxes.py)

推理和历史相机帧用 MMDetection3D 的 `Pack3DDetInputs` 打包。需要地图或占用标注时，`PackMapDetInputs` 附加任务字段。仅评估地图或占用时，标准 nuScenes 数据集关闭检测标注解析。项目负责关键帧自车系对齐、网格边界和监督掩码，通用图像补边与占用混淆矩阵复用 MMCV 和 MMDetection3D。[数据配置](configs/_base_/nuscenes_data.py) · [占用指标](evaluation/occ_metric.py)

项目组件使用 `mmengine` 作用域，正式的上游组件使用其所属作用域。历史实验配置需要更新组件路径、作用域和类名后再运行。同一架构的检查点可通过当前配置加载。[规整后的检测配置](configs/head_transfusion.py)

### 保留的 OpenMMLab 依赖

| 依赖 | 用途 |
| --- | --- |
| `mmdet3d` | nuScenes 数据集、点云与 3D 框结构、多帧点云处理、数据打包和评估，以及 DLA、PointPillars、SECOND、3D IoU 和 NMS 接口。 |
| `mmdet` | 匹配结果、采样器、分类匹配代价、损失、分布式归约和 TransFusion 复用的 DETR 解码层基类。 |
| `mmcv` | 多尺度可变形注意力、CUDA 焦点损失和旋转 NMS 算子、解码层与 FPN 的可配置网络层，以及 `--sync_bn mmcv` 使用的同步批归一化。 |

检测与地图或占用联合训练时，CBGS 按增强前的检测类别抽样。联合配置设 `filter_empty_gt=False`，增强和裁剪后变成空框的帧仍会保留。检测头计算背景分类和热力图损失，框回归权重为零，地图和占用继续使用各自的真值。检测单任务配置通过 `filter_empty_gt=True` 过滤空框。通过命令行切换任务时，可以同时覆盖这一字段调整空框策略。[联合数据配置](configs/_base_/nuscenes_data.py) · [检测单任务配置](configs/head_transfusion.py) · [空框检测目标](models/heads/detection_head.py)

## BEVFormer V2 相机时序版本

时序配置基于单尺度 256 通道模型，默认启用检测、建图和占用三个头。当前帧和历史帧先分别编码为相机 BEV。历史 BEV 对齐到当前网格后，与当前 BEV 沿通道拼接，经残差卷积输出 `[B, 256, 184, 100]`，再与 PointPillars BEV 融合。[时序配置](configs/bevformer_pillars_r50_nuscenes_temporal.py) · [时序编码](models/encoders/view_transform.py)

```bash
config=projects/bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_temporal.py
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config"
uv run --no-sync python -m projects.bevformer_pillars.tools.test "$config" /absolute/path/to/checkpoint.pth
```

**训练。** `history_stride=4` 沿 `prev_sample_token` 选取同场景往前第 4 个关键帧，nuScenes 中约为 2 秒。CBGS 可打乱当前帧的顺序。标准 MMDetection3D infos 缺少帧链接时，数据集查询 `$NUSCENES_ROOT/$NUSCENES_VERSION/sample.json`。历史帧仅加载相机图像和标定，以推理模式生成无梯度的空间 BEV。历史缺失时直接使用当前 BEV。[帧配对与预处理](datasets/nuscenes.py) · [训练前向](models/temporal_detector.py)

**时序对齐。** 每帧的 `G = ego2global` 给出 LiDAR 采集时刻车体系到全局的位姿，`A = lidar_aug_matrix` 记录本帧 BEV 增强。当前格心 `(x, y, 0, 1)` 经 `A_prev @ inverse(G_prev) @ G_cur @ inverse(A_cur)` 回到历史帧增强网格，再对 `prev_bev` 做双线性采样。超出历史覆盖的格子直接使用当前 BEV。[几何实现](models/encoders/temporal_attention.py) · [对齐回归](tests/test_temporal.py)

**连续推理。** `model.eval()` 后依次使用 `test_step` 或 `predict`。每个样本应带有 `scene_token`、`token`、`prev_sample_token`、`timestamp`、`ego2global`、`bev2ego`、`bev_frame`、`ego2img` 和 `lidar_aug_matrix`。模型为活跃场景缓存最近四帧的空间 BEV，按配置的帧间隔取用。数据集提供 `history_sample_token` 时会校验目标历史帧。跳帧或乱序时重新积累历史，开启新的推理会话可调用 `model.reset_history()`。验证和测试按场景时间戳顺序读取关键帧。[连续推理](models/temporal_detector.py) · [评估采样器](datasets/nuscenes.py)

调用方可用 `model.extract_img_feat(imgs, metas, prev_bev=prev, prev_metas=prev_metas, return_memory=True)` 管理缓存。它返回 `(融合后 BEV, 当前空间 BEV)`，将第二项作为后续帧的历史输入即可。历史缺失时省略两个历史参数。

## 单尺度 256 通道版本

单尺度配置默认启用检测、地图和占用。单尺度和 PanoBench 配置从 BEVFormer-tiny 加载 ResNet-50 和相机 BEV 编码器的兼容权重，从 CenterPoint-Pillar 初始化第一层 VFE。`ConvFuser` 将相机的 256 通道和点云的 384 通道特征融合为 `[B, 256, 184, 100]`，格心间距为 0.6 m。检测和地图读取整张特征图，占用头截取近场区域。[单尺度 Python 配置](configs/bevformer_pillars_r50_nuscenes_single_scale.py)

所有训练配置均在 SE 之后执行一次 `fusion_layer.residual`。残差分支先用 `1 × 1` 卷积降到 64 通道，再用 `3 × 3` 卷积聚合邻域，最后用 `1 × 1` 卷积恢复 256 通道并与输入相加。该块增加 69,888 个参数，在默认网格上每帧增加约 1.28 GMAC 的卷积计算量。[融合层](models/fusion.py) · [残差块](models/encoders/bev.py) · [通道配置](configs/_base_/bevformer_pillars.py)

末层卷积权重初始化为零。用 `load_from` 迁移仅缺少该块的检查点时，初始融合输出保持不变。要用旧优化器继续训练，请用原配置恢复。做消融实验时可用 `--cfg-options model.fusion_layer.residual_channels=None` 关闭残差块并保留 SE。

```bash
config=projects/bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_single_scale.py
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config"
# 仅训练检测与地图
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config" \
  --work-dir work_dirs/bevformerv2_pillars_r50_detection_map --cfg-options enable_occ=False
```

## PanoBench-nuScenes 0.2 m 联合训练（Driving 9 类）

[联合配置](configs/bevformer_pillars_r50_panobench_nuscenes_02m_driving.py) 通过样本 token 读取 PanoBench 的 `vs_0.2/<scene>/<sample-token>.npz`，同时使用 nuScenes 的 3D 框和矢量地图监督。检测和建图需要原始 nuScenes 数据、MMDetection3D v2 的训练与验证 infos，以及 `maps/expansion`。加载器按 `occ_class_groups` 将原始标签 ID 0–16 映射为 9 类。训练与评估使用相同的映射，忽略 `valid_mask` 外的体素，有效区域中未被占据的体素标为自由空间（类 0）。[PanoBench 数据说明](https://github.com/fengyi233/PanoBench/blob/main/docs/DATA.md#panobench-nuscenes)

在仓库根目录执行以下命令。解包后将 `PANOBENCH_OCC_ROOT` 指向包含 `scene-*` 的 `vs_0.2` 目录。

```bash
hf download fengyi233/PanoBench --repo-type dataset --local-dir downloads \
  panobench/canonical_occ/panobench_nuscenes/vs_0.2.tar
tar -xf downloads/panobench/canonical_occ/panobench_nuscenes/vs_0.2.tar

export NUSCENES_ROOT=/absolute/path/to/nuscenes
export PANOBENCH_OCC_ROOT="$PWD/data/canonical_occ/panobench_nuscenes/vs_0.2"

config=projects/bevformer_pillars/configs/bevformer_pillars_r50_panobench_nuscenes_02m_driving.py
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config" --amp
```

PanoBench 的 Occ + Detect 使用 `--cfg-options model.map_head=None`。单 Occ 使用 `--cfg-options model.map_head=None model.bbox_head=None`。

训练每卡读取 4 个样本，每 5 个 batch 更新一次参数，单卡等效 batch 为 20。

默认在 `x ∈ [-10.2, 30) m`、`y ∈ [-10.2, 10.2) m`、`z ∈ [-2, 4.4) m` 内按 0.2 米体素训练占用，输出 XYZ 形状为 `201 × 102 × 32`。`occ/mIoU` 在同一近场网格的有效体素上统计，计算均值时排除自由空间。[体素定义](https://github.com/fengyi233/PanoBench/blob/main/utils/labels.py) · [联合训练配置](configs/bevformer_pillars_r50_panobench_nuscenes_02m_driving.py)

相机和 LiDAR 只编码和融合一次，生成 `[B, 256, 184, 100]` 的共享 BEV，XY 格距为 0.6 m。检测和建图读取全图，检测框在 `x ∈ [-30, 80) m`、`y ∈ [-30, 30) m`、`z ∈ [-1, 5.4) m` 内输出。共享传感器输入覆盖 `z ∈ [-2, 5.4) m`，保留占用任务所需的较低点云。FlashOCC 读取含一圈卷积邻域的 `69 × 36` 个粗格，由 `3 × 3` 卷积生成 `67 × 34` 个有效粗格和 64 个通道。3 倍双线性上采样生成 `201 × 102` 个输出格，直接交给 MLP 预测 32 个高度层的 9 类分数。[共享特征路由](models/detector.py) · [占用头](models/heads/occ_head.py) · [输入与标注范围](engine/task_runner.py)

设置 `model.occ_head.coarse_geometry_weight=0.2` 可在训练时给上采样前的 `67 × 34 × 32` 粗格增加几何监督。每个粗格在同一高度上取 `3 × 3` 个细格，用有效体素中非自由空间的比例作为 `1 × 1` 辅助头的 BCE 软标签。整组未知的粗格跳过，推理只调用语义头。[几何辅助损失](models/heads/occ_head.py)

`model.occ_head.roi_xy` 和 `model.occ_head.output_resolution` 决定占用输出与标签的格心，检测范围由检测头设置。新实验写入 `work_dirs/bevformerv2_pillars_r50_panobench_nuscenes_02m_driving`。从类别数不同的旧模型迁移时，用 `load_from` 加载形状匹配的权重，重新训练占用分类层。续训请使用与当前类别映射一致的检查点。

### 从联合 checkpoint 分阶段微调

从同一份训练配置和 checkpoint 开始。第一段只训练占用头，第二段更新三个任务头、透视检测头、点云 BEV 编码和融合层。点云 BEV 编码和融合层的学习率为任务头的 0.3 倍。`--predictor-rms` 控制占用分类器输入的均方根，`--occ-bev-grad-scale` 在联合阶段缩放占用头回传给输入特征的梯度。对照组使用同样的步数和随机种子，并省略这两个参数。

```bash
source_config=/absolute/path/to/saved_panobench_config.py
source_checkpoint=/absolute/path/to/epoch_20.pth
out=work_dirs/panobench_finetune
options=(--predictor-rms 256 --occ-bev-grad-scale 2)

uv run --no-sync python -m projects.bevformer_pillars.tools.finetune_panobench \
  "$source_config" "$source_checkpoint" "$out/head" \
  --stage head --iters 1000 --seed 11 "${options[@]}"
uv run --no-sync python -m projects.bevformer_pillars.tools.finetune_panobench \
  "$source_config" "$out/head/iter_1000.pth" "$out/joint" \
  --stage joint --iters 4000 --seed 12 "${options[@]}"
```

联合阶段结束后使用原验证集评估三个任务，额外记录占用前景召回 `occ/foreground_recall`。导入该阶段的 Trackio 日志时使用 `--preview-unit iter`，验证步数直接从标量日志读取。

下列历史实验脚本使用各自保存的配置与类别映射，复现实验时请配套使用原检查点。设置上文的两个数据路径，并将历史检查点放到对应实验配置的 `load_from` 路径。脚本将指标和新检查点写入当前检出的 `work_dirs`。验证脚本默认使用验证循环，传入 `test` 和检查点路径即可运行测试循环。续训脚本默认依次运行到 4000 和 6000 步，也可传入已有 `to<步数>.py` 配置的目标步数。[加权训练](../../experiments/panobench_metric_finetune_20261202/run_weighted.sh) · [验证与测试](../../experiments/panobench_metric_finetune_20261202/run_calibrated_validation.sh) · [Lovász 续训](../../experiments/panobench_occ_lovasz_resume_20261203/run_continue.sh)

### TrackioHook 曲线与三任务可视化

所有训练配置默认启用 [TrackioHook](../../drivelab/engine/trackio_hook.py)。主进程记录训练总损失、分任务与辅助损失、核心及逐类别验证指标，包括 NDS、mAP、TP 误差、三类地图 AP 和各语义类占用 IoU。

默认每轮验证结束后，对比验证集中按索引均匀选取的 **10 个固定样本**。不足 10 个时展示全部。多卡验证会汇总各进程的实际输出并去重，无需额外推理。更改验证频率后，预览也跟随验证。

- **检测与建图 3D**　`visuals/det_map_ground_truth_3d` 和 `visuals/det_map_prediction_3d` 分别显示真值和预测，使用同一帧按高度着色的 LiDAR 点云、空心检测框和地图线。优先复用验证批次的点云。若缺少点云文件，仍显示检测框和地图线。
- **独立占用体素**　[体素对照图](../../drivelab/visualization/voxel_vis.py) `visuals/occupancy_voxels` 将真值和预测左右并排，显示单帧前景 IoU、召回率和体素尺寸。蓝色箭头表示自车朝向，距离每 10 m 标注一次。黄色检测框仅保留中心在占用范围内的目标，背面三条边用虚线表示。[交互视图](../../drivelab/visualization/vis_3d_cam.py) `visuals/occupancy_ground_truth_3d` 和 `visuals/occupancy_prediction_3d` 复用原始网格的外表面与光照，忽略空闲和未观测体素。
- **检测与在线建图**　[组合 BEV](../../drivelab/visualization/bev_vis.py) `visuals/multitask_bev` 在同一自车坐标系叠加检测框和地图线，虚线框标示占用范围。`visuals/camera_projection` 仅投影检测框和地图线，前后三路各成一组，每个视角的真值和预测上下对齐。仅启用占用任务时会跳过相机图。
- **全景 3D**　`visuals/ground_truth_3d` 和 `visuals/prediction_3d` 展示检测框、地图线、六路相机视锥纹理和相机着色的 LiDAR 点云。体素保留在独立的近场场景中。
- **分任务诊断**　`visuals/detection_bev` 和 `visuals/vector_map_bev` 保留各自的空间范围。`visuals/occupancy_bev` 展示语义俯视图、误差分布和高度剖面。

在 Trackio 的 **Media & Tables → 3D Objects** 中点击对应的 GLB 卡片。左键拖动旋转，右键拖动平移，滚轮缩放。点击 **Reset camera** 恢复初始视角，**Fullscreen** 进入全屏。

首个样本使用上述名称，其余样本追加 `_idx<验证集索引>`，方便跨轮比较。三任务全部开启时，默认每轮验证为 10 个样本生成 60 张 PNG 和 60 个 GLB，保存在 `$work_dir/trackio_previews/epoch_<epoch>_iter_<step>/`。

`vis_3d` 控制体素对照图和全部 GLB。设置 `vis_det_map_3d=False` 可单独关闭检测建图点云视图及其额外读盘。`vis_camera_proj` 控制六路相机，`vis_bev` 控制组合 BEV 和分任务诊断图。各视图共用检测与地图预测阈值 `score_thr=0.25`。

训练命令可追加 `--cfg-options default_hooks.trackio.preview_count=4` 调整数量，或用 `--cfg-options 'default_hooks.trackio.preview_indices=[0,100,500]'` 指定样本及顺序。显式索引优先。设置 `default_hooks.trackio.save_previews=False` 仅保留 Trackio 中的媒体，`default_hooks.trackio.vis_validation=False` 仅记录标量，`default_hooks.trackio.enable=False` 关闭 Trackio。

在另一个终端启动[本地面板](https://huggingface.co/docs/trackio/launch)，打开 `http://127.0.0.1:7864`。默认存储目录为工作目录的同级 `trackio/`。自定义工作目录时，可在 `show` 前加 `--store <存储目录>`，以训练日志中的 `store` 为准。

```bash
# 通用配置
uv run --no-sync python -m projects.bevformer_pillars.tools.track_training --project bevformer-pillars show

# PanoBench 0.2 m 配置
uv run --no-sync python -m projects.bevformer_pillars.tools.track_training --project panobench-nuscenes-02m show
```

也可以对历史实验的 `scalars.json` 进行旁路导入与 3D 场景补染。

```bash
tracker=projects/bevformer_pillars/tools/track_training.py

# 可选：离线导入历史 scalars.json 并从检查点补染分任务 2D BEV 与 3D GLB
uv run --script "$tracker" metrics "$run_dir/$timestamp/vis_data/scalars.json" \
  --name "$timestamp" --batch-size 4 --accumulation 5 --detailed --follow \
  --preview-config "$run_dir/bevformer_pillars_r50_panobench_nuscenes_02m_driving.py"
```

旁路提供 `--preview-config` 后，会从对应的检查点同时生成分任务 2D BEV 图像与可旋转的真值/预测 3D GLB 场景。[渲染工具](tools/render_panobench.py) · [Trackio 3D 媒体](https://huggingface.co/docs/trackio/track#logging-3d-objects)

## FlashOCC 语义占用

Occ3D 占用头默认预测前方 30 m、后方及左右各 10 m。在增强后的自车系中，`model.occ_head.roi_xy=(-10, -10, 30, 10)` 依次指定 `(xmin, ymin, xmax, ymax)`，`output_resolution=0.1` 指定 XY 格宽（米）。Occ3D 和 PanoBench 均从 `[B, C, X, Y]` 的 0.6 m 共享 BEV 取出近场粗格，执行 `3 × 3` 卷积和 ReLU，再双线性采样到各自的输出格心，格距分别为 0.1 m 和 0.2 m。[占用头配置](configs/head_flashocc.py) · [特征提取与预测](models/heads/occ_head.py)

近场覆盖 `x ∈ [-10, 30) m`、`y ∈ [-10, 10) m`，首末格心分别为 `(-9.95, -9.95) m`、`(29.95, 9.95) m`。高度区间为 `[-1, 5.4) m`，共 16 层，每层 0.4 m，首末层中心为 −0.8 m 和 5.2 m。分类输出为 `[B, 400, 200, 16, 18]`，单样本 `pred_occ_semantics[x, y, z]` 为 `[400, 200, 16]`。`metainfo["occ_grid_range"]` 记录实际外沿 `(-10, -10, -1, 30, 10, 5.4)`。可用 `model.occ_head.roi_xy=None` 预测整张 BEV，或用 `model.occ_head.output_resolution=None` 按共享 BEV 格距预测。训练入口会将两项设置同步到标签加载器和评估器。[格心和边界计算](geometry/occ_grid.py) · [FlashOCC 原版 2D 头](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/dense_heads/bev_occ_head.py#L149-L206)

占用任务需要 Occ3D-nuScenes 的 `gts/<scene-name>/<sample-token>/labels.npz`。默认在 `$NUSCENES_ROOT/gts` 查找，也可以用 `OCC3D_ROOT` 指向解压后的 `gts` 目录。源标签使用 LiDAR 关键帧车体坐标、XYZ 轴序、0.4 m 体素和 18 类，17 表示自由空间。训练和评估将每个 0.1 m 预测格的三维格心通过 `inverse(lidar_aug_matrix)` 映射到原始 Occ3D 体素，按同一个源索引读取 `semantics` 和 `mask_camera`。多个细格落入同一源体素时共享其标签。超出标注范围或不可见的体素记为 255，在交叉熵和 IoU 中忽略。[标注格式](https://github.com/Tsinghua-MARS-Lab/Occ3D#occ3d-nuscenes) · [占用标注采样](datasets/occ_data.py) · [占用评估](evaluation/occ_metric.py)

分布式训练按全局批次的有效体素数归一化占用交叉熵。各进程的可见体素数可以不同，全局都无可见体素时占用损失为零。`occ/mIoU` 在本项目网格的有效体素上计算，逐类累计交并比，再对有并集的非自由空间类别取均值，数值范围为 0–1。各类（含自由空间）的 IoU 同时输出。与官方原生网格结果做对比时需统一范围、分辨率和可见性掩码。

### 部署时调整占用范围

`model.occ_head.roi_xy` 在构建时确定输出格心。独立导出占用头时，输入是共享 BEV，输出是目标范围内的分类分数。PanoBench 默认以标准 ONNX `Resize` 将 `67 × 34` 的粗格放大 3 倍，输出为 `[B, 201, 102, 32, 9]`。开启 `model.occ_head.upsample_aligned_roi` 时，输出边界要落在共享粗格的边界上，粗格与输出格的格宽比须为整数。使用任意窗口的物理格心采样时，可设置 `model.occ_head.upsample_aligned_roi=False`，使用 ONNX opset 17 导出 `GridSample`。[PanoBench 配置](configs/bevformer_pillars_r50_panobench_nuscenes_02m_driving.py) · [坐标计算](geometry/occ_grid.py)

| 运行需求 | 部署方式 |
| --- | --- |
| 临时缩小或移动输出窗口，且仍在已导出范围内 | 在后处理里按输出网格的格距切片，继续使用同一个引擎。输出附带裁后实际物理边界、轴序和格距。引擎内占用头的计算量相同。 |
| 不同工况需要不同范围，且小范围需要更低的推理耗时 | 在训练和验证覆盖的范围内，为常用窗口分别导出固定尺寸的占用头，共用上游 BEV。用目标硬件实测各档耗时。 |
| 扩大占用头的计算范围 | 检查新增区域是否在共享 BEV 和训练标签的有效覆盖内，在新区域评估精度，再导出新范围的占用头。若需要超出共享 BEV，还需同步调整相机、点云和融合网格。 |

例如在 Occ3D 的默认输出中只取左右各 8 m、后 5 m、前 20 m，单样本切片为 `pred_occ_semantics[50:300, 20:180, :]`，形状为 `[250, 160, 16]`，实际边界为 `(-5, -8, -1, 20, 8, 5.4)`。后处理裁剪会从已预测的 8 万个 XY 格中取 4 万格。单独导出这个小窗口时，占用头只对这 4 万格做分类。窗口边界落在细格中间时，可按同一左闭右开规则选择格心并报告实际外沿。

Occ3D 使用 PanoBench 的 XY 范围时，0.1 m 格距对应 `402 × 204` 的输出。

## 在线矢量建图

默认配置输出三类二维折线。类别 0 为车道与道路分隔线（`divider`），1 为人行横道轮廓（`ped_crossing`），2 为道路与车道面并集的边界（`boundary`）。一次推理返回同一传感器时刻的目标框与局部地图。每条折线包含 20 个有序的自车系平面坐标点，单位为米。[地图头](models/heads/map_head.py) · [MapTRv2 原论文](https://arxiv.org/abs/2308.05736)

```python
sample = model.test_step(batch)[0]  # model.eval()
boxes = sample.pred_instances_3d
vectors = sample.pred_map_vectors
xy, scores, labels = vectors.points, vectors.scores, vectors.labels
```

这是适配共享 BEV 的 MapTRv2 地图头。默认采用 128 维、3 层解码器、50 个一对一实例查询，训练时额外使用 100 个一对多查询，每个真值复制 2 次。实例和点查询分别做自注意力，可变形交叉注意力在融合 BEV 上采样并逐层细化参考点。训练包含逐层分类、点坐标、边方向和 BEV 语义掩码监督。开放线匹配正反两种顺序，闭合轮廓支持循环起点和双向遍历。相机编码器由所选配置决定，地图头默认从头训练。[上游 MapTRv2 配置](https://github.com/hustvl/MapTR/blob/e03f097abef19e1ba3fed5f471a8d80fbfa0a064/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py) · [地图头配置](configs/head_maptrv2.py)

启用地图任务时，训练和评估需要 nuScenes **map expansion v1.3**。将四个城市的 JSON 放在 `$NUSCENES_ROOT/maps/expansion/`。样本所属城市通过 `$NUSCENES_ROOT/v1.0-trainval/{sample,scene,log}.json` 查询。mini 数据设置 `NUSCENES_VERSION=v1.0-mini`。地图顶点只提供全局 XY。将其沿全局竖直方向投到参考自车系的 `z=0` 平面，再施加本次 BEV 增强、按实际矩形裁剪。这个投影计入车辆俯仰和侧倾。在线推理只读取相机和点云。依赖包括 Shapely、SciPy 和 OpenCV。[官方地图数据](https://motional-nuscenes.s3.amazonaws.com/public/v1.0/nuScenes-map-expansion-v1.3.zip) · [标注与打包](datasets/map_data.py)

`tools/test.py` 同时运行常规 nuScenes 目标评估与 `VectorMapMetric`。地图指标对预测和真值折线按弧长重采样，用 0.5、1.0、1.5 m 三个对称 Chamfer 距离阈值报告各类别 AP 和 `map/mAP`。指标使用此项目的前 80 m 非对称范围。nuScenes 官方目标检测指标按类别只计入半径 30、40 或 50 m 内的目标，因此前方 50–80 m 的目标不会计入官方检测 mAP。[地图评估实现](evaluation/map_metric.py) · [nuScenes 检测协议](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)

## 从 BEVFormer 和 PointPillars 检查点初始化

`pretrained=imagenet` 从 ImageNet 初始化 ResNet-50。`pretrained=bevformer_tiny` 从 BEVFormer-tiny 迁移 ResNet-50 和相机空间编码器。两种设置都用官方 nuScenes CenterPoint-Pillar 初始化第一层 VFE。相机分支检查点完整覆盖主干时，加载器会跳过单独的 ImageNet 初始化。[权重配置](configs/_base_/bevformer_pillars.py)

```bash
config=projects/bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_single_scale.py
uv run --no-sync python -m projects.bevformer_pillars.tools.train "$config" --cfg-options pretrained=bevformer_tiny
```

| 已核对的官方检查点 | 在默认模型中实际加载的参数及缓冲区 |
| --- | --- |
| ResNet-50（ImageNet） | 载入主干的 265 个卷积和 BatchNorm 张量。该文件省略了 53 个 BatchNorm 批次计数器，分类层 `fc` 的权重与偏置会被忽略。[权重文件](https://download.pytorch.org/models/resnet50-0676ba61.pth) |
| BEVFormer-tiny（R50，nuScenes） | ResNet-50 主干的全部 318 个张量，以及相机空间编码器前两层各 17 个张量，覆盖空间交叉注意力的采样偏移、注意力权重、特征投影与输出投影，以及前馈网络和三处 LayerNorm。[上游配置](https://github.com/fundamentalvision/BEVFormer/blob/66b65f3a1f58caf0507cb2a971b9c0e7f842376c/projects/configs/bevformer/bevformer_tiny.py) · [官方检查点](https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_tiny_epoch_24.pth) |
| CenterPoint-Pillar（nuScenes，默认点云权重） | 第一层 VFE 的 6 个张量，含 `[64, 11]` 线性权重。源模型柱宽为 0.2 m。本配置按 0.30 m 构柱，将每组 2 × 2 根柱聚合到一个 0.60 m 的相机 BEV 格。[官方 Circle NMS 权重](https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220811_031844-191a3822.pth) · [源 PFN 配置](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/_base_/models/centerpoint_pillar02_second_secfpn_nus.py) |
| PointPillars（KITTI，三类别） | 第一层 VFE 的 5 个张量，来自 BatchNorm 的权重、偏置、运行统计量和计数器。KITTI 比本项目少一维时间差特征，首层权重为 `[64, 10]`，本项目初始化第一层 VFE 的线性权重。[官方权重索引](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/pointpillars/metafile.yml) |

官方 tiny 的 BEV 为 `50 × 50`，本项目为 `184 × 100`，BEV query 和行列位置编码按本项目网格初始化。相机嵌入按本项目的相机顺序初始化。原 FPN 处理单个 C5 特征，本项目 FPN 在多个步长上融合特征，因此自动匹配跳过原 FPN 中同名同形状的卷积。透视检测头、V2 时序融合层和融合后的任务层独立初始化。[源模型结构](https://github.com/fundamentalvision/BEVFormer/blob/66b65f3a1f58caf0507cb2a971b9c0e7f842376c/projects/configs/bevformer/bevformer_tiny.py) · [参数映射](models/pretrained.py)

MMDetection3D 提供 Circle NMS 和 DCN 检测头两个 nuScenes CenterPoint-Pillar 检查点。两者都用 `PillarFeatureNet → PointPillarsScatter → SECOND`。默认将 CenterPoint-Pillar 的 `pfn_layers.0` 权重映射到 `vfe_layers.0`。第二层 VFE、点云卷积和 SECONDFPN 按项目配置初始化。[官方权重索引](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/centerpoint/metafile.yml#L71-L95) · [本项目的点云与融合配置](configs/_base_/bevformer_pillars.py)

用 `--cfg-options` 分别覆盖 `model.img_backbone.init_cfg.checkpoint`、`model.camera_pretrained.checkpoint` 和 `model.lidar_pretrained.checkpoint`，即可使用本地 ResNet-50、相机分支或点云检查点。将 `model.img_backbone.init_cfg`、`model.camera_pretrained` 或 `model.lidar_pretrained` 设为 `None` 可关闭对应的初始化。

```python
from mmengine.config import Config

cfg = Config.fromfile('projects/bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_single_scale.py')
cfg.merge_from_dict({
    'model.img_backbone.init_cfg.checkpoint': '/path/to/resnet50-0676ba61.pth',
    'model.camera_pretrained.checkpoint': '/path/to/bevformer_tiny.pth',
    'model.lidar_pretrained.checkpoint': '/path/to/pointpillars.pth',
})
cfg.dump('bevformer_pillars_local_weights.py')
```

自动匹配支持原始 state dict、MMEngine 的 `state_dict` 包装和 DDP 的 `module.` 前缀。加载器按模块、参数名和形状匹配，识别 BEVFormer V1 编码器以及 MMDetection3D 的 `voxel_encoder` 和 `pts_voxel_encoder`。日志给出每个目标模块匹配数、总张量数和形状冲突示例。某一路整份文件没有匹配到任何模型参数时，初始化报错并指出文件名。

本项目自身的分支权重可以按原模块名加载。复用 `view_transform` 下的 BEV query、位置编码和相机嵌入时，需核对源配置的物理范围、网格轴序与相机顺序。自有 PFN 权重还需核对原始点特征顺序，本配置为 `(x, y, z, intensity, Δt)`。自定义源前缀可写成 `dict(checkpoint=path, prefixes=dict(pts_voxel_encoder='my_pfn'), strict=False)`。显式指定 `prefixes` 时默认严格检查所选模块。从使用 0.25 m 柱和 1 × 1 点云投影的整模检查点微调时，使用 `load_from` 加载形状兼容的权重，重新初始化当前的 2 × 2 点云卷积和优化器。若源 BEV 为 0.25 m，还需按当前的 184 × 100 网格重新初始化 BEV query 和行列位置编码。从同一参考系、网格和架构的训练断点恢复使用 `--resume`。恢复时可关闭各分支的预训练初始化。

当前融合卷积权重形状为 `[256, 640, 3, 3]`。从旧的 512 通道模型迁移时，使用 `load_from` 导入兼容的权重，并创建新的优化器。旧 PFN 可通过 `model.lidar_pretrained.checkpoint` 初始化第一层 VFE。恢复旧实验进度时，使用保存的旧训练配置执行 `--resume`。

早期以雷达传感器原点建网格的整模断点使用另一套前向轴和高度基准。以左前相机曝光时刻建网格的旧版本使用相同的车体轴向，但输出时刻与当前训练目标有逐帧变化的偏移。使用这些权重初始化后，应在 LiDAR 关键帧车体系下训练并评估。BEVFormer 和 CenterPoint-Pillar 的分支权重加载方式见上文。

## 两路 BEV 如何对齐

| 位置 | 几何约定与默认输出 |
| --- | --- |
| 物理范围 | `LIDAR_TOP` 采集时刻的车体系。纵向 X 为 `[−30, 80) m`，横向 Y 为 `[−30, 30) m`，高度 Z 为 `[−1, 5.4) m` |
| 相机 BEV | FPN 输出步长 8 的 256 通道特征图。两层 BEVFormer 编码器在 `0.6 × 0.6 m` 的格子中心查询，末层的 256 维特征直接重排为 `[B, 256, 184, 100]` |
| 点云 BEV | `PointToPillars` 按 `0.30 × 0.30 m` 分柱，每根柱覆盖 `[-1, 5.4) m`。两层 `HardVFE` 编码后，scatter 输出 `[B, 64, 200, 368]`（先 y 后 x）。步长为 2 的 2 × 2 卷积把每组四根柱映射到一个 0.6 m 格，作为 SECOND 第一阶段的首层。三个阶段的特征经 SECONDFPN 对齐并拼接成 384 通道。交换空间轴后得到 `[B, 384, 184, 100]` |
| 融合与任务头 | `ConvFuser` 按相机、点云的顺序拼接成 640 通道，经 `3 × 3` 卷积、SE 通道门控和共享残差块输出 256 通道。检测按 `0.6 m/格` 解码，地图掩码形状为 `[100, 184]`（y、x），近场占用按 `0.1 m/格` 输出 `[400, 200, 16]`（x、y、z） |

两张网格的起始边界都是 `(−30, −30) m`，索引从 0 起算。融合格 `(ix, iy)` 的中心为 `(−30 + (ix + 0.5) × 0.6, −30 + (iy + 0.5) × 0.6)`。相机 BEV 在这个位置查询，点云卷积窗口使用纵向 x 编号 `2ix、2ix+1` 和横向 y 编号 `2iy、2iy+1` 的四根柱。窗口的几何中心就是相机格心。例如格 `(50, 75)` 的中心为 `(0.30, 15.30) m`，覆盖点云柱网格的第 100、101 列和第 150、151 行。检测头已经接收 0.6 m 特征，因此按 0.6 m 解码，`out_size_factor = 1`。

自定义 BEV 尺寸时，点云编码在网格上界补齐到四格的整数倍，SECONDFPN 输出裁回相机网格后再融合。[点云前向](models/detector.py)

每一格包含下边界。固定 `x=0.33 m` 时，`y=14.999 m` 属于格 `(50, 74)`，`y=15.000 m` 和 `15.001 m` 都属于格 `(50, 75)`。关键帧和历史帧分别以 float32 存储点坐标，恰在边界的静止点经独立编码、配准后也可能分居两侧。核对位姿时先将连续坐标与采集位姿的独立回算结果比较。点云、检测热力图、地图辅助掩码和 Occ3D 源标签各自按配置生成双精度物理边界，用同一分格规则定位坐标。检测框中心的训练和推理范围均为 `x ∈ [−30, 80)`、`y ∈ [−30, 30)`、`z ∈ [−1, 5.4)`。占用裁剪对格心应用同样的左闭右开约定。[网格实现](geometry/grid.py) · [范围筛选](datasets/transforms.py) · [检测框编解码](models/heads/detection_head.py)

两路的计算网格都从纵向 −30 m 延伸到 80.4 m，因此纵向 368、横向 200 的柱网格恰好对应 184 × 100 个融合格（x、y）。最后一排覆盖 79.8–80.4 m，格心在 80.1 m。只有 79.8–80 m 接收有效点云，检测框中心和地图折线的前界均为 80 m。占用预测的前界独立配置为 30 m。[网格配置](configs/bev_grid.py) · [柱网格对齐与下采样](models/encoders/pillar.py)

`bev_grid.py` 写明默认物理范围、格宽、网格尺寸和补边后的范围。修改文件中的默认网格时，把相关字段一起更新。Runner 校验这些值，报错会列出不一致的字段与期望值。单次实验可以用 `--cfg-options bev_resolution=0.5` 等参数覆盖输入，Runner 会同步推导模型、标注和评估用的网格。程序内合并覆盖后可调用 `cfg = configure_task_data(cfg)` 获得生效值。[网格配置](configs/bev_grid.py) · [配置解析](engine/task_runner.py)

点云预处理配置为 `voxel=False`，增强后的原始点直接进入 `PointToPillars`。同一 XY 格内不同高度的点进入同一根柱，保留各自的 z、强度和时间差。每柱最多取 32 个点，按输入顺序保留，训练与推理每个样本的柱数上限分别为 60,000 和 80,000。传给 `HardVFE` 和 scatter 的坐标为 `(batch, 0, iy, ix)`。编码前按实际点数将补位清零，两层 VFE 都在固定的 32 个槽上执行逐点编码和柱内最大池化。第一层把池化结果拼回逐点特征，第二层输出每柱 64 通道。[分柱实现](models/encoders/pillar.py) · [点云分支配置](configs/_base_/bevformer_pillars.py)

### 数据增强和两路对齐

历史 LiDAR sweep 在增强前统一到关键帧。nuScenes v2 的 `lidar2sensor` 把关键帧坐标变换到历史传感器坐标。设其旋转和平移为 `R, t`，按行存储的历史点用 `(p_sweep - t) @ R` 回到关键帧，点的第五维保存时间差。训练在候选数超过 9 时随机取 9 帧，验证和推理按采集时间取最近 9 帧。场景首帧的历史字段缺失或为空列表时，都按配置的 `pad_empty_sweeps` 处理。这一步补偿自车运动，运动目标在历史时刻的位置仍可能与当前帧不同。[历史点云加载](datasets/transforms.py) · [训练与测试管线](configs/_base_/nuscenes_data.py)

| 训练增强 | 参数与用途 | 对齐处理 |
| --- | --- | --- |
| 固定缩放、裁剪、水平翻转 | 六台相机各自缩放到宽 800、高 450，左右各裁 16 像素，顶部裁 2 行，保留底边。训练时每台以 0.5 概率水平翻转 | `img_aug_matrix` 依次计入缩放、裁剪偏移和翻转，按裁剪后的边界判断可见性 |
| 亮度、对比度、饱和度扰动 | 六路共用系数，区间分别为 0.85–1.15、0.85–1.15、0.90–1.10，模拟光照变化 | 只作用于 RGB 值，像素坐标和占用可见性保持对应 |
| LiDAR 全局旋转、缩放、平移、左右镜像 | 绕 z 轴 ±45°、尺度 0.9–1.1、平移标准差为 `(0.5, 0.5, 0) m`，沿横向 y 以 0.5 概率镜像 | 点和框使用同一 `lidar_aug_matrix`。地图标注变换后裁剪。相机参考点和占用格心用它的逆矩阵回到原始标定坐标 |
| 点云随机稀疏化 | 每帧采样 0–10% 的丢点概率，模拟回波密度变化 | 保留点的 XYZ、强度、时间差不变，框、地图和稠密占用真值仍对应真实场景 |

训练、验证和推理共用同一个裁剪窗口。在缩放后的图像上保留 `x ∈ [16, 784)`、`y ∈ [2, 450)` 的像素，直接得到输入张量 `[B, 6, 3, 448, 768]`，无需补边。对 nuScenes 的 `1600 × 900` 原图，未翻转时的像素中心投影为 `u′ = 0.5(u + 0.5) − 0.5 − 16`、`v′ = 0.5(v + 0.5) − 0.5 − 2`。训练时的水平翻转在裁剪后执行，令 `u′ ← 767 − u′`。[数据配置](configs/_base_/nuscenes_data.py) · [图像变换](datasets/transforms.py)

在 `image_transforms` 中可单独移除、替换或调整缩放和裁剪的顺序。裁剪窗口按这一步收到的图像尺寸计算。`train_image_transforms` 为当前帧和历史帧添加颜色扰动和独立翻转，删除 `RandomImageFlip` 即可只关闭图像翻转。

自定义图像变换放在 `LoadMultiViewImages` 和 `FormatMultiViewImages` 之间。此时 `results["img"]` 是未补边的 RGB Pillow 图像列表。几何变换把自己的像素中心变换矩阵左乘到每路 `img_aug_matrix`，保留原始标定。最后一步统一转成 NumPy 数组，记录各路有效尺寸 `view_shapes`，按需补到共同的 `img_shape`。

固定窗口可以用下面这一步替换 `ResizeMultiViewImages` 和 `CropMultiViewImages`，在同一视野内一次重采样到较小尺寸。省略 `output_size` 时输出裁剪尺寸。旧实验快照中的 `LoadCroppedMultiViewImages` 和 `LoadFullFrameMultiViewImages` 仍可直接加载。

```python
dict(
    type="ResizeCropMultiViewImages",
    resize_size=(800, 450),
    crop_size=(768, 448),
    keep_bottom=True,
    output_size=(576, 336),
)
```

设 `T = lidar2ego` 为关键帧雷达的安装外参。关键帧和已合并的历史点先经 `T` 进入车体系，再经 `A = lidar_aug_matrix` 增强并分柱。检测框重心也经同一个 `T` 变换，再换回 MMDetection3D 的底部中心表示。对相机 `i`，`ego2img[i] = lidar2img[i] @ inverse(T)`。nuScenes v2 的每路 `lidar2img[i]` 已包含从该关键帧到该相机曝光时刻的自车运动。每个 BEV 参考点先撤销 `A`，经 `ego2img` 投影和透视除法，再施加本相机的 `img_aug_matrix`，采样结果写回原查询格。[坐标变换](datasets/transforms.py) · [图像投影](models/encoders/view_transform.py)

未增强的共享 BEV 和 Occ3D 源标签使用同一车体系，`bev2ego` 为 4 × 4 单位阵。撤销 BEV 增强后，Occ 语义和可见性使用同一源体素索引。地图用关键帧的 `ego2global` 确定车身平面在全局 XY 上的投影。检测框以该时刻的车体系返回。官方 nuScenes JSON 以全局坐标输出，类别距离在 LiDAR 采集时刻的自车 XY 平面筛选。[Occ3D 发布方的样本位姿](https://github.com/Tsinghua-MARS-Lab/CVT-Occ/blob/main/tools/data_converter/nuscenes_occ_converter_own.py#L237-L269) · [占用标注](datasets/occ_data.py) · [地图标注](datasets/map_data.py) · [检测导出](evaluation/detection_metric.py)

nuScenes 的原始检测框在全局系直立。MMDetection3D v2 存储框在 LiDAR 系的 `yaw_pitch_roll[0]` 以及全局水平速度投到 LiDAR XY 的两个分量。加载时用 LiDAR 的全局航向还原框的全局航向，用标定反解速度，再把这两个水平向量投到参考自车 XY。导出时撤销 BEV 增强并反解该投影，得到全局直立框朝向和全局水平速度。这个处理保留了车身俯仰和侧倾时的方向关系。[v2 标签来源](https://github.com/open-mmlab/mmdetection3d/blob/main/tools/dataset_converters/nuscenes_converter.py#L226-L255) · [训练变换](datasets/transforms.py) · [检测导出](evaluation/detection_metric.py)

## 验证

```bash
uv run --no-sync python -m pytest -q projects/bevformer_pillars/tests
```

坐标回归覆盖两路增强的独立或组合变换、历史点云配准、裁剪边界内外的投影、旧版整图输入的补边屏蔽，以及矩形网格上四根子柱与一个相机格的对应关系。点云测试另外覆盖 80 m 前界、非整数比例的面积权重及其反向传播。[对齐测试](tests/test_alignment.py) · [柱网格测试](tests/test_pillars.py)

配置测试覆盖三个任务头的八种开关组合、训练标签和评估器选择。权重测试用本地合成检查点验证两路独立加载、部分匹配和失败重试。端到端测试覆盖联合损失、反向传播和预测。将 `NUSCENES_DEMO_ROOT` 指向 MMDetection3D 的 nuScenes 示例数据目录可额外验证一帧六相机与点云推理。[配置测试](tests/test_config.py) · [权重测试](tests/test_pretrained.py) · [端到端测试](tests/test_fusion.py)

时序测试覆盖位姿与增强的组合、批内不同场景的隔离、跳帧重置和训练梯度。默认分辨率下的 CPU 联调使用一帧带三任务标注的真实 nuScenes 样本，复用其六路图像并将位姿平移 0.6 m 构造前驱。一次联合优化更新了时序注意力参数。在同一当前帧上，启用和清空历史缓存得到不同的相机 BEV。真实连续序列的精度尚未评测。[时序测试](tests/test_temporal.py)

地图测试覆盖增强后的裁剪、闭合轮廓匹配、一对多查询隔离及 Chamfer AP 阈值。占用测试逐格核对 0.1 m 采样的物理位置，比较局部裁剪与全图插值后裁剪的预测和梯度，并核对增强后的标签、可见性掩码、IoU 和分布式损失归一化。[矢量地图测试](tests/test_map_vectors.py) · [占用测试](tests/test_occupancy.py)

早期的 CPU 验证使用临时的 MMDetection3D 检出，其中上游 LSS 池化 CUDA 扩展改为按需导入。当时的前向使用 PyTorch 的 XY 分柱和 MMCV 可变形注意力的 CPU 实现。分柱测试覆盖同一 XY 不同高度、多样本、空点云和柱数、点数上限。上表三个官方检测器的匹配张量均与源文件逐项核对。检测头生成 200 个初始候选，再按物理范围筛选框中心。

### 自车系实测

用 nuScenes `v1.0-mini` 10 个场景、404 个关键帧的原始 `calibrated_sensor`、`ego_pose` 和全局标注独立复核了 LiDAR 关键帧车体系。各帧的 `bev2ego` 均为单位阵。下表为坐标误差，检测项使用真值往返导出。

| 核对项 | 结果 |
| --- | --- |
| 图像与点云 | 对 84,928 个可见点和视图组合，六路投影的最大误差小于 0.00044 像素，可见性判定全部一致。144,727 个点经位姿与 BEV 增强后的最大 XYZ 距离误差小于 0.020 mm。 |
| 检测 | 有无 BEV 增强两组各导出 11,868 个框，类别距离筛选与原始标注一致。两组的最大中心误差小于 0.14 mm，朝向误差小于 0.00004°，水平速度误差小于 0.000005 m/s。 |
| 时序 BEV | 394 对真实相邻帧的网格内部采样最大误差小于 0.24 mm，7,249,600 个格心的历史覆盖判定全部一致。 |
| 地图与 Occ | 一帧在有无 BEV 增强两组设置下，440 个分隔线采样点回到全局地图的最大偏差小于 0.013 mm。两组各 1,280,000 个 Occ 格心的源体素索引、语义与可见性组合标签均与独立回采结果一致。 |

v2 infos 将位姿矩阵保存为 FP32。范围和体素索引按左闭右开规则判断，在边界附近可能与原始双精度位姿落到相邻格。用 `scene-0061` 的三个连续真实关键帧运行三任务时序模型，后两帧均读取了各自直接前驱的相机 BEV，并完成检测 JSON 导出。[坐标回归](tests/test_ego_frame.py) · [边界回归](tests/test_alignment.py) · [时序回归](tests/test_temporal.py)

在 nuScenes `scene-0061` 第一帧的六路图像、点云、检测框、地图和 Occ3D 标签上，用单尺度时序配置完成了一步三任务联合优化、推理和 nuScenes 检测 JSON 导出。训练用同帧图像和相差 0.6 m 的位姿构造前驱。共享特征为 `[1, 256, 184, 100]`，Occ 输出为 `[400, 200, 16]`。随机增强后有 480,191 个有效训练体素，关闭随机几何增强时有 426,704 个有效评估体素。该帧左前相机比 LiDAR 早 43.107 ms，两次采集之间自车向前移动 0.399 m，这段运动计入该相机的投影矩阵。该次联调只验证训练与推理链路，完整验证集精度有待实测。[自车系坐标回归](tests/test_ego_frame.py)

### 原 LiDAR 系验证记录

在官方 nuScenes `scene-0061` 样例及新加坡 one-north 扩展地图上，未经随机增强的真值包含 11 条分隔线、5 条人行横道轮廓、7 条道路边界。使用两路预训练权重运行检测与建图时，相机与点云进入融合层的形状均为 `[1, 256, 100, 184]`，其中相机特征和末层 `[1, 18400, 256]` 输出的重排结果逐元素相等。训练更新了相机注意力、PFN、融合卷积和地图点回归层。

用 0.1 m 的时序配置在该样例上完成了一次三任务联合优化和推理。增强后有 361,314 个有效体素参与监督，更新了占用分类层。推理得到 `[200, 400, 16]`，按原始标签回采的 354,696 个有效体素完成 IoU 计算。独立导出单尺度占用头到 ONNX（opset 17）后，在相同的 FP32 输入上，ONNX Runtime CPU 与 PyTorch 的分类分数最大绝对差为 `2.1 × 10⁻⁶`。这次验证覆盖单帧联调和算子导出，完整验证集精度与目标硬件耗时尚待实测。

此前用 0.6 m 占用配置给同一帧加入 Occ3D 真值后，在 CPU 上跑通了三任务联合训练。在整张 BEV 上验证占用分支时，这次增强后有 18,476 个占用体素参与监督。再移除框标注，仅启用占用头，训练只产生 `occ.loss_ce`，测试只报告占用指标。

在同一 0.6 m 近场配置下，增强标签与全网格标签的对应切片逐体素一致。通过 `tools/train.py` 完成三任务联合优化，并通过 `tools/test.py` 重载检查点和执行地图与占用评估。

### 旧版整图输入与 0.6 m 占用网格的同帧增强对照

使用上述真实帧、单尺度模型和同一组权重，在 CPU 上分别计算训练损失及梯度。各组恢复相同的 BatchNorm 初始状态并固定模型前向的随机种子。关闭随机图像增强时使用完整图像和 0.48 的固定缩放。下表的投影差比较实际 BEV 投影与从原始框中心、相机标定和实际图像尺寸独立计算的像素位置。

| 随机增强 | 范围内目标框 / 地图折线 | 有效占用体素 | 六相机可见框中心最大投影差（px） | 检测热力图损失 | 地图点回归损失 | 占用交叉熵 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 58 / 23 | 10,046 | 0.00013 | 632.71 | 37.354 | 3.04628 |
| 仅图像 | 58 / 23 | 10,046 | 0.00011 | 632.89 | 37.354 | 3.04606 |
| 仅点云 | 47 / 21 | 8,062 | 0.00024 | 778.85 | 43.235 | 2.99851 |
| 图像与点云 | 47 / 21 | 8,062 | 0.00017 | 780.36 | 43.235 | 2.99859 |

仅改变图像增强时，三类标注和点云分支 BEV 逐项一致。开启点云增强后，检测热力图峰值及框回归目标与增强后的框一致，地图点回投原地图时距同类边界或分隔线小于 0.000004 m。近场全部 36,448 个体素的目标类别和忽略标记均与独立采样的 Occ3D 真值一致。四组中三个任务头及融合层均得到非零、有限的梯度。

将同一帧分别按 0.441 和 0.519 缩放后放入一个批次，预处理补边后的画布为高 480、宽 832。与各自单独投影相比，两份样本的可见性掩码完全一致，可见位置的最大差约 0.000061 像素。

该六相机样例位于场景首帧，历史点云另行核对。在 10° 旋转叠加平移的已知位姿对照中，静止点的关键帧位置为 `(0.33, 15.33) m`。原加载器算出 `y=14.997895 m`，水平误差约 0.39 m。修复后恢复到 `y=15.33 m`，格号为 `(50, 75)`。在 MMDetection3D 自带的两条历史记录上，200 个点相对采集位姿独立回算的 XYZ 各分量最大差为 `8.84 × 10⁻⁷ m`。边界回归还覆盖了合法跨格、恰在边界的点，以及同类检测框高斯热力图重叠时的峰值位置。[历史点云与边界对齐测试](tests/test_alignment.py)

另用该真实帧构造无框场景，把检测标注移出范围后通过训练数据集加载。框回归损失为零，背景检测、21 条地图折线和 8,062 个有效占用体素均参与反向传播。在双进程 CPU Gloo 回归中，两侧有效占用体素数分别为 `(1, 4)`、`(0, 1)` 和 `(0, 0)` 时，平均梯度均与合并批次的交叉熵梯度一致。[空框联合训练测试](tests/test_fusion.py) · [分布式占用测试](tests/test_occupancy.py)
