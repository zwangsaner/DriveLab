# BEVFormer + PointPillars 检测、矢量建图与语义占用预测

本项目使用 MMEngine 的 Python 配置选择 nuScenes 3D 检测、矢量地图和语义占用任务。TransFusion、MapTRv2 和 FlashOCC 共享同一次 BEV 特征提取。相机分支用 ResNet-50 和 FPN 提取同一关键帧的六路图像特征。每个 BEV 格子有一个 query，在四个高度上投影到可见相机，用可变形注意力采样图像特征。基础配置逐帧生成相机 BEV。时序配置在每层自注意力中读取上一关键帧的相机 BEV。点云沿用 nuScenes 的当前关键帧和最多九个历史 sweep。

共享 BEV 使用 `LIDAR_TOP` 关键帧采集时刻的车体坐标系。原点取 nuScenes 车体参考原点，X 向前、Y 向左、Z 向上，高度范围为 `[-1, 5.4) m`。点云、检测框、地图和 Occ 均以此帧为准。六路相机各用自身曝光时刻的位姿投影，输入顺序按 BEVFormer 的相机嵌入排列。样本元信息中的 `bev_reference_sensor` 为 `LIDAR_TOP`，`timestamp` 为该关键帧的时间戳。[坐标变换](datasets/transforms.py) · [数据配置](configs/_base_/nuscenes_data.py)

## 代码入口

| 要修改的内容 | 对应文件 |
| --- | --- |
| 检测范围、柱宽、BEV 分辨率与轴顺序 | [网格配置](configs/bev_grid.py) · [格心与索引](geometry/grid.py) · [占用裁剪范围](geometry/occ_grid.py) |
| 模型组装、模态融合和预训练权重 | [公共模型配置](configs/_base_/bevformer_pillars.py) · [融合网络](models/detector.py) · [时序融合网络](models/temporal_detector.py) · [分支权重加载](models/pretrained.py) |
| 相机和点云 BEV 编码器 | [相机投影与编码](models/encoders/view_transform.py) · [相机时序注意力](models/encoders/temporal_attention.py) · [PointPillars](models/encoders/pillar.py) |
| 检测、矢量建图和占用任务头 | [TransFusion](models/heads/detection_head.py) · [MapTRv2](models/heads/map_head.py) · [FlashOCC](models/heads/occ_head.py) |
| 数据集、增强和训练标注 | [数据配置](configs/_base_/nuscenes_data.py) · [nuScenes 帧配对](datasets/nuscenes.py) · [传感器增强](datasets/transforms.py) · [地图标注](datasets/map_data.py) · [占用标注](datasets/occ_data.py) |
| 验证与测试指标 | [自车系检测框导出](evaluation/detection_metric.py) · [矢量地图 AP](evaluation/map_metric.py) · [占用 IoU](evaluation/occ_metric.py) |
| 任务开关、训练调度和检查点 | [按启用的任务选择监督与评估器](engine/task_runner.py) · [训练配置](configs/_base_/runtime.py) |

项目的 Python 包名为 `projects.bevformer_pillars`，配置直接从 `models`、`datasets` 等子包导入实现，方便在 IDE 中跳转。[模块入口](__init__.py)

## 运行

配置采用 MMEngine 纯 Python 写法。在 IDE 中将解释器指向仓库根目录的 `.venv/bin/python`，可从 `type=ResNet`、`type=PillarFeatureNet` 或 `type=SingleFrameBEVFormer` 跳转到实现。双尺度模型从基础配置选择任务和权重，单尺度及相机时序模型使用各自的配置。[基础配置](configs/bevformer_pillars_r50_nuscenes.py) · [单尺度配置](configs/bevformer_pillars_r50_nuscenes_single_scale.py) · [时序配置](configs/bevformer_pillars_r50_nuscenes_temporal.py)

`uv` 使用系统 Python 3.12 创建 `.venv`。项目使用 PyTorch 2.7.1（CUDA 12.8）、MMEngine 0.11.0rc3、MMDetection3D 1.4.0 和 MMDetection 3.3.0。MMEngine 的候选版包含 Python 3.12 配置解析修复。MMDetection3D 和 MMDetection 要求 `mmcv<2.2.0`，因此使用 MMCV 2.1.0。[MMEngine 配置修复](https://github.com/open-mmlab/mmengine/pull/1669) · [版本兼容表](https://mmdetection3d.readthedocs.io/en/latest/notes/faq.html)

在 Linux x86-64 上准备系统 Python 3.12 及开发头文件、`uv`、Git、C++ 编译器和 CUDA Toolkit 12.8，然后在本仓库根目录执行安装脚本。脚本按照 `uv.lock` 同步依赖，从源码编译 MMCV，并在 `.deps/mmdetection3d` 编译同版本 BEVFusion 的 `bev_pool_ext` 和 `voxel_layer`。`CUDA_HOME` 默认为 `/usr/local/cuda`，两套扩展都按 `pyproject.toml` 中的 `TORCH_CUDA_ARCH_LIST` 编译，当前值 `8.9` 对应 RTX 4090。[对应版本的 BEVFusion](https://github.com/open-mmlab/mmdetection3d/tree/fe25f7a51d36e3702f961e198894580d83c4387b/projects/BEVFusion)

```bash
bash scripts/setup-cuda.sh
```

训练和测试命令也在仓库根目录执行。将 `NUSCENES_ROOT` 设为本机数据目录，目录应包含 `samples/`、`sweeps/`、`nuscenes_infos_train.pkl`、`nuscenes_infos_val.pkl` 和评估所用的元数据。[nuScenes 数据准备](https://mmdetection3d.readthedocs.io/en/latest/advanced_guides/datasets/nuscenes.html)

```bash
export MMDET3D_ROOT="$PWD/.deps/mmdetection3d"
export NUSCENES_ROOT=/absolute/path/to/nuscenes

config=bevformer_pillars/configs/bevformer_pillars_r50_nuscenes.py
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config"
uv run --locked python "$MMDET3D_ROOT/tools/test.py" "$config" /absolute/path/to/checkpoint.pth
```

默认每卡一个样本，训练 20 个 epoch。ResNet-50 加载 torchvision 的 ImageNet 权重。离线环境可以用 `--cfg-options model.img_backbone.init_cfg.checkpoint=/path/to/resnet50.pth` 指向本地权重。

## 按任务选择模型头

各任务的 `head_*.py` 可直接传给 `train.py` 或 `test.py`。文件中写明默认启用的模型头、训练数据管线、数据集和评估器，公共模型、网格和 nuScenes 数据参数通过继承复用。[公共模型配置](configs/_base_/bevformer_pillars.py) · [数据参数](configs/_base_/nuscenes_data.py)

| 任务 | 训练和测试配置 |
| --- | --- |
| 目标检测 | [head_transfusion.py](configs/head_transfusion.py) |
| 矢量建图 | [head_maptrv2.py](configs/head_maptrv2.py) |
| 语义占用 | [head_flashocc.py](configs/head_flashocc.py) |

```bash
config=bevformer_pillars/configs/head_flashocc.py
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config"
uv run --locked python "$MMDET3D_ROOT/tools/test.py" "$config" /absolute/path/to/checkpoint.pth
```

基础配置启用检测和地图，加上 `--cfg-options enable_occ=True` 即启用占用。单尺度和时序配置默认启用三个任务，可用 `--cfg-options enable_occ=False` 关闭占用。也可以把相应的模型头设为 `None`，三项都关闭时训练入口直接跳过优化。[基础配置](configs/bevformer_pillars_r50_nuscenes.py)

训练和测试入口使用配置中的 `BEVTaskRunner`。它在解析 Python 继承和命令行覆盖后，按实际启用的头选择标注加载器、采样和评估器。仅做地图或占用时，训练数据可以没有 `instances`，空框帧也可用于监督。程序内使用 `RUNNERS.build(cfg)` 构建相同的训练器。测试和部署的模型前向都只读取传感器，评估器按需读取对应真值。[任务选择实现](engine/task_runner.py)

检测与地图或占用联合训练时，CBGS 按增强前的检测类别抽样。联合配置设 `filter_empty_gt=False`，增强和裁剪后变成空框的帧仍会保留。检测头计算背景分类和热力图损失，框回归权重为零，地图和占用继续使用各自的真值。检测单任务配置通过 `filter_empty_gt=True` 过滤空框。通过命令行切换任务时，可以同时覆盖这一字段调整空框策略。[联合数据配置](configs/_base_/nuscenes_data.py) · [检测单任务配置](configs/head_transfusion.py) · [空框检测目标](models/heads/detection_head.py)

## BEVFormer 相机时序版本

时序配置基于单尺度 256 通道模型，默认启用检测、建图和占用三个头。每帧先得到六路相机特征，两层编码器分别用双时间槽的可变形自注意力读取上一帧相机 BEV 和当前查询，再对当前图像做空间交叉注意力。编码器输出的相机 BEV 为 `[B, 256, 184, 100]`，随后与已对齐到参考时刻自车系的 PointPillars BEV 融合。两层时序注意力可加载官方 BEVFormer-tiny 的采样偏移、注意力权重、值投影和输出投影，共 16 个参数张量。[时序配置](configs/bevformer_pillars_r50_nuscenes_temporal.py) · [时序注意力](models/encoders/temporal_attention.py)

```bash
config=bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_temporal.py
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config"
uv run --locked python "$MMDET3D_ROOT/tools/test.py" "$config" /absolute/path/to/checkpoint.pth
```

**训练。** 每个样本由当前关键帧及同场景的直接前驱组成，CBGS 可打乱当前帧的顺序。数据集从 infos 中读取 `scene_token` 和 `prev_sample_token`（或 `prev`）。标准 MMDetection3D infos 缺少这些字段时，按样本 token 查询 `$NUSCENES_ROOT/$NUSCENES_VERSION/sample.json`。历史分支只读取相机图像和标定，以推理模式、无梯度生成 `prev_bev`。当前帧计算所有已启用任务的损失并更新时序注意力。场景首帧或训练 infos 中缺少前驱记录时，以当前查询初始化时间槽。[帧配对与预处理](datasets/nuscenes.py) · [训练前向](models/temporal_detector.py)

**时序对齐。** 每帧的 `G = ego2global` 给出 LiDAR 采集时刻车体系到全局的位姿，`A = lidar_aug_matrix` 记录本帧 BEV 增强。当前格心 `(x, y, 0, 1)` 经 `A_prev @ inverse(G_prev) @ G_cur @ inverse(A_cur)` 回到上一帧增强网格，再对 `prev_bev` 做双线性采样。两帧分别使用各路相机的投影和图像增强矩阵，超出历史覆盖的格子使用当前查询。[几何实现](models/encoders/temporal_attention.py) · [对齐回归](tests/test_temporal.py)

**连续推理。** `model.eval()` 后依次使用 `test_step` 或 `predict`。每个样本应带有 `scene_token`、`token`、`prev_sample_token`、`timestamp`、`ego2global`、`bev2ego`、`bev_frame`、`ego2img` 和 `lidar_aug_matrix`。模型为当前批次的每个场景保存一个已分离梯度的相机 BEV。只有场景、直接前驱 token 和时间顺序都匹配时才复用。切换场景、跳帧或乱序时重新开始，开启新的推理会话可调用 `model.reset_history()`。验证和测试采样器把整个场景分给同一进程，按时间戳顺序访问关键帧。[连续推理](models/temporal_detector.py) · [评估采样器](datasets/nuscenes.py)

调用方也可以自行管理相机缓存。将归一化后的当前多视图图像和同场景相邻两帧的元数据传入 `model.extract_img_feat(imgs, metas, prev_bev=prev, prev_metas=prev_metas)`，返回的相机 BEV 可供下一帧使用。场景首帧或前驱缺失时省略两个历史参数。

## 单尺度 256 通道版本

单尺度配置默认启用检测、地图和占用。相机和点云分支分别加载 BEVFormer-tiny 和 CenterPoint-Pillar 的匹配权重。`ConvFuser` 输出的 256 通道 BEV 经过一个 SECOND 阶段，包含两层步长为 1 的 `3 × 3` 卷积，每层后接 BN 和 ReLU。共享特征为 `[B, 256, 184, 100]`，格心间距为 0.6 m。检测和地图读取整张特征图，占用头截取近场区域。融合后的共享编码部分有 1,180,672 个参数，双尺度配置的 SECOND 与 SECONDFPN 合计有 4,576,768 个参数。[单尺度 Python 配置](configs/bevformer_pillars_r50_nuscenes_single_scale.py)

```bash
config=bevformer_pillars/configs/bevformer_pillars_r50_nuscenes_single_scale.py
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config"
# 仅训练检测与地图
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config" --cfg-options model.occ_head=None
```

## PanoBench-nuScenes 0.2 m 联合训练

[联合配置](configs/bevformer_pillars_r50_panobench_nuscenes_02m.py) 通过样本 token 读取 PanoBench 的 `vs_0.2/<scene>/<sample-token>.npz`，同时使用 nuScenes 的 3D 框和矢量地图监督。检测和建图需要原始 nuScenes 数据、MMDetection3D v2 的训练与验证 infos，以及 `maps/expansion`。占用将稀疏标注解为 17 类，`valid_mask` 外的体素忽略，有效区域中未被占据的体素标为自由空间（类 0）。[PanoBench 数据说明](https://github.com/fengyi233/PanoBench/blob/main/docs/DATA.md#panobench-nuscenes)

在仓库根目录执行以下命令。解包后将 `PANOBENCH_OCC_ROOT` 指向包含 `scene-*` 的 `vs_0.2` 目录。

```bash
hf download fengyi233/PanoBench --repo-type dataset --local-dir downloads \
  panobench/canonical_occ/panobench_nuscenes/vs_0.2.tar
tar -xf downloads/panobench/canonical_occ/panobench_nuscenes/vs_0.2.tar

export MMDET3D_ROOT="$PWD/.deps/mmdetection3d"
export NUSCENES_ROOT=/absolute/path/to/nuscenes
export PANOBENCH_OCC_ROOT="$PWD/data/canonical_occ/panobench_nuscenes/vs_0.2"

config=bevformer_pillars/configs/bevformer_pillars_r50_panobench_nuscenes_02m.py
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config" --amp
```

训练每卡读取 4 个样本，每 5 个 batch 更新一次参数，单卡等效 batch 为 20。

默认在 `x ∈ [-10, 30) m`、`y ∈ [-10, 10) m`、`z ∈ [-2, 4.4) m` 内按 0.2 米体素训练占用，输出 XYZ 形状为 `200 × 100 × 32`。`occ/mIoU` 在同一近场网格的有效体素上统计，占用分支输出逐体素语义类别。[体素定义](https://github.com/fengyi233/PanoBench/blob/main/utils/labels.py) · [联合训练配置](configs/bevformer_pillars_r50_panobench_nuscenes_02m.py)

### Trackio 曲线与 3D 对照

Trackio 从 MMEngine 的 `scalars.json` 读取历史和新增记录。训练曲线显示三个任务各自参与优化的损失之和。验证曲线显示检测 NDS、地图 mAP 和占用 mIoU。学习率、梯度范数、吞吐量和峰值显存用于诊断训练。逐层损失和逐类指标可在 MMEngine 原日志查看。[Trackio 面板](https://huggingface.co/docs/trackio/launch)

将 `run_dir` 和 `timestamp` 设为训练输出目录和运行时间戳。分别运行日志读取器和本地面板。多卡训练的 `--batch-size` 填各卡实际 batch 之和。用 `--iters-per-epoch` 可以把按 epoch 编号的验证点对到对应训练迭代。

```bash
tracker=bevformer_pillars/tools/track_training.py
uv run --script "$tracker" metrics "$run_dir/$timestamp/vis_data/scalars.json" \
  --name "$timestamp" --batch-size 4 --accumulation 5 --follow \
  --preview-config "$run_dir/bevformer_pillars_r50_panobench_nuscenes_02m.py"

uv run --script "$tracker" show
```

提供 `--preview-config` 后，每次验证完成时会从对应的 epoch 检查点在 CPU 上渲染固定验证帧。Trackio 的 Media 页提供可旋转的真值和预测 3D 场景，分别叠加 LiDAR、3D 框、车身平面上的地图折线及原生高度上的 0.2 米语义体素外表面。两份场景共用官方有效掩码。[渲染工具](tools/render_panobench.py) · [Trackio 3D 媒体](https://huggingface.co/docs/trackio/track#logging-3d-objects)

## FlashOCC 语义占用

占用头默认预测前方 30 m、后方及左右各 10 m。在增强后的自车系中，`model.occ_head.roi_xy=(-10, -10, 30, 10)` 依次指定 `(xmin, ymin, xmax, ymax)`，`output_resolution=0.1` 指定 XY 格宽（米）。在基础配置中用 `enable_occ=True` 启用占用时，可用 `flashocc_head.roi_xy` 和 `flashocc_head.output_resolution` 调整模板。共享 BEV 为 `[B, C, X, Y]`，格宽 0.6 m。占用头先裁出覆盖近场的原始特征，再按目标格心双线性采样到 0.1 m，最后运行 FlashOCC 的空间卷积和分类器。裁剪包含插值所需的相邻粗格，并为 `3 × 3` 卷积额外计算一圈细格。单尺度、双尺度和时序配置共用此定义。[占用头配置](configs/head_flashocc.py) · [特征截取与预测](models/heads/occ_head.py)

近场覆盖 `x ∈ [-10, 30) m`、`y ∈ [-10, 10) m`，首末格心分别为 `(-9.95, -9.95) m`、`(29.95, 9.95) m`。高度区间为 `[-1, 5.4) m`，共 16 层，每层 0.4 m，首末层中心为 −0.8 m 和 5.2 m。分类输出为 `[B, 400, 200, 16, 18]`，单样本 `pred_occ_semantics[x, y, z]` 为 `[400, 200, 16]`。`metainfo["occ_grid_range"]` 记录实际外沿 `(-10, -10, -1, 30, 10, 5.4)`。可用 `model.occ_head.roi_xy=None` 预测整张 BEV，或用 `model.occ_head.output_resolution=None` 按共享 BEV 格距预测。训练入口会将两项设置同步到标签加载器和评估器。[格心和边界计算](geometry/occ_grid.py) · [FlashOCC 原版 2D 头](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/models/dense_heads/bev_occ_head.py#L149-L206)

占用任务需要 Occ3D-nuScenes 的 `gts/<scene-name>/<sample-token>/labels.npz`。默认在 `$NUSCENES_ROOT/gts` 查找，也可以用 `OCC3D_ROOT` 指向解压后的 `gts` 目录。源标签使用 LiDAR 关键帧车体坐标、XYZ 轴序、0.4 m 体素和 18 类，17 表示自由空间。训练和评估将每个 0.1 m 预测格的三维格心通过 `inverse(lidar_aug_matrix)` 映射到原始 Occ3D 体素，按同一个源索引读取 `semantics` 和 `mask_camera`。多个细格落入同一源体素时共享其标签。超出标注范围或不可见的体素记为 255，在交叉熵和 IoU 中忽略。[标注格式](https://github.com/Tsinghua-MARS-Lab/Occ3D#occ3d-nuscenes) · [占用标注采样](datasets/occ_data.py) · [占用评估](evaluation/occ_metric.py)

分布式训练按全局批次的有效体素数归一化占用交叉熵。各进程的可见体素数可以不同，全局都无可见体素时占用损失为零。`occ/mIoU` 在本项目网格的有效体素上计算，逐类累计交并比，再对有并集的非自由空间类别取均值，数值范围为 0–1。各类（含自由空间）的 IoU 同时输出。与官方原生网格结果做对比时需统一范围、分辨率和可见性掩码。

### 部署时调整占用范围

建议用覆盖实际工况的最大近场范围训练和导出占用头。`model.occ_head.roi_xy` 是模型构建参数，决定该头计算的范围。默认参数下，头先从共享 BEV 截取 `x[32:101]、y[32:68]` 的粗格，执行固定 6 倍双线性 `Resize`，再按细格索引裁出卷积上下文，最后输出 `400 × 200` 个 XY 位置。插值沿用 `align_corners=False` 的半像素格心约定。[占用配置](configs/head_flashocc.py) · [坐标计算](geometry/occ_grid.py) · [ONNX Resize](https://onnx.ai/onnx/operators/onnx__Resize.html)

| 运行需求 | 部署方式 |
| --- | --- |
| 临时缩小或移动输出窗口，且仍在已导出范围内 | 在后处理里按 0.1 m 网格切片，继续使用同一个引擎。输出附带裁后实际物理边界、轴序和格距。引擎内占用头的计算量相同。 |
| 不同工况需要不同范围，且小范围需要更低的推理耗时 | 在训练和验证覆盖的范围内，为常用窗口分别导出固定尺寸的占用头，共用上游 BEV。用目标硬件实测各档耗时。 |
| 扩大占用头的计算范围 | 检查新增区域是否在共享 BEV 和训练标签的有效覆盖内，在新区域评估精度，再导出新范围的占用头。若需要超出共享 BEV，还需同步调整相机、点云和融合网格。 |

例如在默认输出中只取左右各 8 m、后 5 m、前 20 m，单样本切片为 `pred_occ_semantics[50:300, 20:180, :]`，形状为 `[250, 160, 16]`，实际边界为 `(-5, -8, -1, 20, 8, 5.4)`。后处理裁剪会从已预测的 8 万个 XY 格中取 4 万格。单独导出这个小窗口时，占用头只对这 4 万格做分类。窗口边界落在细格中间时，可按同一左闭右开规则选择格心并报告实际外沿。

如果业务允许微调米数，希望外沿也对齐 0.6 m 粗格，覆盖原需求的最小外接窗口是 `x ∈ [-10.2, 30) m、y ∈ [-10.2, 10.2) m`，输出为 `402 × 204`。默认配置保留前 30 m 和其余三侧各 10 m 的精确边界。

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

公共配置的 `pretrained` 预设成对设置相机和点云权重。两种预设都用官方 nuScenes CenterPoint-Pillar 初始化 PFN。`imagenet` 用 torchvision ResNet-50 初始化相机主干，`bevformer_tiny` 用官方 BEVFormer-tiny 初始化相机分支。两路加载的参数都参与微调。[权重配置](configs/_base_/bevformer_pillars.py)

```bash
config=bevformer_pillars/configs/bevformer_pillars_r50_nuscenes.py
uv run --locked python "$MMDET3D_ROOT/tools/train.py" "$config" --cfg-options pretrained=bevformer_tiny
```

| 原配置后缀 | 基础配置的启动参数 |
| --- | --- |
| `_pretrained.py` | `--cfg-options pretrained=imagenet` |
| `_bevformer_tiny.py` | `--cfg-options pretrained=bevformer_tiny` |
| `_flashocc.py` | `--cfg-options pretrained=bevformer_tiny enable_occ=True` |

从原 `_flashocc.py` 实验目录恢复时，传入 `--work-dir ./work_dirs/bevformer_pillars_r50_nuscenes_flashocc`。

| 已核对的官方检查点 | 在默认模型中实际加载的参数及缓冲区 |
| --- | --- |
| BEVFormer-tiny（R50，nuScenes） | ResNet-50 的 318 个张量。原编码器前两层各 17 个张量，覆盖空间交叉注意力的采样偏移、注意力权重、特征投影与输出投影，以及前馈网络和三处 LayerNorm。[上游配置](https://github.com/fundamentalvision/BEVFormer/blob/66b65f3a1f58caf0507cb2a971b9c0e7f842376c/projects/configs/bevformer/bevformer_tiny.py) · [官方检查点](https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_tiny_epoch_24.pth) |
| CenterPoint-Pillar（nuScenes，默认点云权重） | PFN 的 6/6 个张量，含首层 `[64, 11]` 线性权重。源模型柱宽为 0.2 m。本配置按 0.30 m 构柱，将每组 2 × 2 根柱聚合到一个 0.60 m 的相机 BEV 格。[官方 Circle NMS 权重](https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220811_031844-191a3822.pth) · [源 PFN 配置](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/_base_/models/centerpoint_pillar02_second_secfpn_nus.py) |
| PointPillars（KITTI，三类别） | PFN 的 5/6 个张量，来自 BatchNorm 的权重、偏置、运行统计量和计数器。KITTI 比本项目少一维时间差特征，首层权重为 `[64, 10]`，该层使用本项目的初始化。[官方权重索引](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/pointpillars/metafile.yml) |

官方 tiny 的 BEV 为 `50 × 50`，本项目为 `184 × 100`，BEV query 和行列位置编码按本项目网格初始化。相机嵌入按本项目的相机顺序初始化。单帧分支跳过原模型的时序注意力。原 FPN 处理单个 C5 特征，本项目 FPN 在多个步长上融合特征，因此自动匹配跳过原 FPN 中同名同形状的卷积。融合层及其后的共享 SECOND、SECONDFPN 和 TransFusionHead 均使用本项目的初始化。[源模型结构](https://github.com/fundamentalvision/BEVFormer/blob/66b65f3a1f58caf0507cb2a971b9c0e7f842376c/projects/configs/bevformer/bevformer_tiny.py) · [参数映射](models/pretrained.py)

MMDetection3D 提供 Circle NMS 和 DCN 检测头两个 nuScenes CenterPoint-Pillar 检查点。两者都用 `PillarFeatureNet → PointPillarsScatter → SECOND`。Scatter 只把柱特征放回网格，没有可训练参数。源 SECOND 从 64 通道柱特征提取三个阶段的特征，本项目的 SECOND 接收融合后的 256 通道特征并使用两个阶段，因此默认只从该检查点迁移 PFN。[官方权重索引](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/centerpoint/metafile.yml#L71-L95) · [本项目的点云与融合配置](configs/_base_/bevformer_pillars.py)

单独选择某一路或使用本地检查点时，直接用 `--cfg-options` 设置 `model.camera_pretrained.checkpoint`、`model.lidar_pretrained.checkpoint` 和 `model.img_backbone.init_cfg=None`。将对应的 `checkpoint` 设为 `None` 可跳过该路加载。也可以用 Python 读取基础配置、覆盖权重路径并导出新配置。

```python
from mmengine.config import Config

cfg = Config.fromfile('bevformer_pillars/configs/bevformer_pillars_r50_nuscenes.py')
cfg.merge_from_dict({
    'model.img_backbone.init_cfg': None,
    'model.camera_pretrained.checkpoint': '/path/to/bevformer_tiny.pth',
    'model.lidar_pretrained.checkpoint': '/path/to/pointpillars.pth',
})
cfg.dump('bevformer_pillars_local_weights.py')
```

自动匹配支持原始 state dict、MMEngine 的 `state_dict` 包装和 DDP 的 `module.` 前缀。加载器按模块、参数名和形状匹配，识别 BEVFormer V1 编码器以及 MMDetection3D 的 `voxel_encoder` 和 `pts_voxel_encoder`。日志给出每个目标模块匹配数、总张量数和形状冲突示例。某一路整份文件没有匹配到任何模型参数时，初始化报错并指出文件名。

本项目自身的分支权重可以按原模块名加载。复用 `view_transform` 下的 BEV query、位置编码和相机嵌入时，需核对源配置的物理范围、网格轴序与相机顺序。自有 PFN 权重还需核对原始点特征顺序，本配置为 `(x, y, z, intensity, Δt)`。自定义源前缀可写成 `dict(checkpoint=path, prefixes=dict(pts_voxel_encoder='my_pfn'), strict=False)`。显式指定 `prefixes` 时默认严格检查所选模块。从使用 0.25 m 柱和 1 × 1 点云投影的整模检查点微调时，使用 `load_from` 加载形状兼容的权重，重新初始化当前的 2 × 2 点云卷积和优化器。若源 BEV 为 0.25 m，还需按当前的 184 × 100 网格重新初始化 BEV query 和行列位置编码。从同一参考系、网格和架构的训练断点恢复使用 `--resume`。恢复时可将两路预训练 `checkpoint` 设为 `None`。

当前融合卷积的权重形状为 `[256, 512, 3, 3]`。从融合输入宽度不同的旧整模检查点微调时，使用 `load_from` 加载兼容的参数，并重新初始化融合卷积和优化器。

早期以雷达传感器原点建网格的整模断点使用另一套前向轴和高度基准。以左前相机曝光时刻建网格的旧版本使用相同的车体轴向，但输出时刻与当前训练目标有逐帧变化的偏移。使用这些权重初始化后，应在 LiDAR 关键帧车体系下训练并评估。BEVFormer 和 CenterPoint-Pillar 的分支权重加载方式见上文。

## 两路 BEV 如何对齐

| 位置 | 几何约定与默认输出 |
| --- | --- |
| 物理范围 | `LIDAR_TOP` 采集时刻的车体系。纵向 X 为 `[−30, 80) m`，横向 Y 为 `[−30, 30) m`，高度 Z 为 `[−1, 5.4) m` |
| 相机 BEV | FPN 输出步长 8 的 256 通道特征图。两层 BEVFormer 编码器在 `0.6 × 0.6 m` 的格子中心查询，末层的 256 维特征直接重排为 `[B, 256, 184, 100]` |
| 点云 BEV | `PointToPillars` 按 `0.30 × 0.30 m` 分柱，每根柱覆盖 `[-1, 5.4) m` 的高度范围。PFN 编码后，scatter 输出 `[B, 64, 200, 368]`（先 y 后 x）。一个无填充、步长 2 的 2 × 2 卷积把每组四根柱映射到 `[B, 256, 100, 184]`。交换空间轴后得到 `[B, 256, 184, 100]` |
| 融合与任务头 | `ConvFuser` 按相机、点云的顺序拼接成 512 通道，再用 `3 × 3` 卷积输出 256 通道。任务头输入为 256 通道（单尺度 SECOND）或 512 通道（双尺度 SECOND 和 SECONDFPN）。检测按 `0.6 m/格` 解码，地图掩码形状为 `[100, 184]`（y、x），近场占用按 `0.1 m/格` 输出 `[400, 200, 16]`（x、y、z） |

两张网格的起始边界都是 `(−30, −30) m`，索引从 0 起算。融合格 `(ix, iy)` 的中心为 `(−30 + (ix + 0.5) × 0.6, −30 + (iy + 0.5) × 0.6)`。相机 BEV 在这个位置查询，点云卷积窗口使用纵向 x 编号 `2ix、2ix+1` 和横向 y 编号 `2iy、2iy+1` 的四根柱。窗口的几何中心就是相机格心。例如格 `(50, 75)` 的中心为 `(0.30, 15.30) m`，覆盖点云柱网格的第 100、101 列和第 150、151 行。检测头已经接收 0.6 m 特征，因此按 0.6 m 解码，`out_size_factor = 1`。

每一格包含下边界。固定 `x=0.33 m` 时，`y=14.999 m` 属于格 `(50, 74)`，`y=15.000 m` 和 `15.001 m` 都属于格 `(50, 75)`。关键帧和历史帧分别以 float32 存储点坐标，恰在边界的静止点经独立编码、配准后也可能分居两侧。核对位姿时先将连续坐标与采集位姿的独立回算结果比较。点云、检测热力图、地图辅助掩码和 Occ3D 源标签各自按配置生成双精度物理边界，用同一分格规则定位坐标。检测框中心的训练和推理范围均为 `x ∈ [−30, 80)`、`y ∈ [−30, 30)`、`z ∈ [−1, 5.4)`。占用裁剪对格心应用同样的左闭右开约定。[网格实现](geometry/grid.py) · [范围筛选](datasets/transforms.py) · [检测框编解码](models/heads/detection_head.py)

两路的计算网格都从纵向 −30 m 延伸到 80.4 m，因此纵向 368、横向 200 的柱网格恰好对应 184 × 100 个融合格（x、y）。最后一排覆盖 79.8–80.4 m，格心在 80.1 m。只有 79.8–80 m 接收有效点云，检测框中心和地图折线的前界均为 80 m。占用预测的前界独立配置为 30 m。[网格配置](configs/bev_grid.py) · [柱网格对齐与下采样](models/encoders/pillar.py)

`bev_grid.py` 写明默认物理范围、格宽、网格尺寸和补边后的范围。修改文件中的默认网格时，把相关字段一起更新。Runner 校验这些值，报错会列出不一致的字段与期望值。单次实验可以用 `--cfg-options bev_resolution=0.5` 等参数覆盖输入，Runner 会同步推导模型、标注和评估用的网格。程序内合并覆盖后可调用 `cfg = configure_task_data(cfg)` 获得生效值。[网格配置](configs/bev_grid.py) · [配置解析](engine/task_runner.py)

点云预处理配置为 `voxel=False`，增强后的原始点直接进入 `PointToPillars`。同一 XY 格内不同高度的点进入同一根柱，保留各自的 z、强度和时间差。每柱最多取 32 个点，按输入顺序保留，训练与推理每个样本的柱数上限分别为 60,000 和 80,000。传给 PFN 和 scatter 的坐标为 `(batch, 0, iy, ix)`。配置中的 `pts_voxel_encoder` 对应官方 CenterPoint-Pillar 检查点里的 `PillarFeatureNet`。[分柱实现](models/encoders/pillar.py) · [点云分支配置](configs/_base_/bevformer_pillars.py)

### 数据增强和两路对齐

历史 LiDAR sweep 在增强前统一到关键帧。nuScenes v2 的 `lidar2sensor` 把关键帧坐标变换到历史传感器坐标。设其旋转和平移为 `R, t`，按行存储的历史点用 `(p_sweep - t) @ R` 回到关键帧，点的第五维保存时间差。训练在候选数超过 9 时随机取 9 帧，验证和推理按采集时间取最近 9 帧。场景首帧的历史字段缺失或为空列表时，都按配置的 `pad_empty_sweeps` 处理。这一步补偿自车运动，运动目标在历史时刻的位置仍可能与当前帧不同。[历史点云加载](datasets/transforms.py) · [训练与测试管线](configs/_base_/nuscenes_data.py)

| 训练增强 | 参数与用途 | 对齐处理 |
| --- | --- | --- |
| 固定缩放、裁剪、水平翻转 | 六台相机各自缩放到宽 800、高 450，左右各裁 16 像素，顶部裁 2 行，保留底边。训练时每台以 0.5 概率水平翻转 | `img_aug_matrix` 依次计入缩放、裁剪偏移和翻转，按裁剪后的边界判断可见性 |
| 亮度、对比度、饱和度扰动 | 六路共用系数，区间分别为 0.85–1.15、0.85–1.15、0.90–1.10，模拟光照变化 | 只作用于 RGB 值，像素坐标和占用可见性保持对应 |
| LiDAR 全局旋转、缩放、平移、左右镜像 | 绕 z 轴 ±45°、尺度 0.9–1.1、平移标准差为 `(0.5, 0.5, 0) m`，沿横向 y 以 0.5 概率镜像 | 点和框使用同一 `lidar_aug_matrix`。地图标注变换后裁剪。相机参考点和占用格心用它的逆矩阵回到原始标定坐标 |
| 点云随机稀疏化 | 每帧采样 0–10% 的丢点概率，模拟回波密度变化 | 保留点的 XYZ、强度、时间差不变，框、地图和稠密占用真值仍对应真实场景 |

训练、验证和推理共用同一个裁剪窗口。在缩放后的图像上保留 `x ∈ [16, 784)`、`y ∈ [2, 450)` 的像素，直接得到输入张量 `[B, 6, 3, 448, 768]`，无需补边。对 nuScenes 的 `1600 × 900` 原图，未翻转时的像素中心投影为 `u′ = 0.5(u + 0.5) − 0.5 − 16`、`v′ = 0.5(v + 0.5) − 0.5 − 2`。训练时的水平翻转在裁剪后执行，令 `u′ ← 767 − u′`。[数据配置](configs/_base_/nuscenes_data.py) · [图像变换](datasets/transforms.py)

设 `T = lidar2ego` 为关键帧雷达的安装外参。关键帧和已合并的历史点先经 `T` 进入车体系，再经 `A = lidar_aug_matrix` 增强并分柱。检测框重心也经同一个 `T` 变换，再换回 MMDetection3D 的底部中心表示。对相机 `i`，`ego2img[i] = lidar2img[i] @ inverse(T)`。nuScenes v2 的每路 `lidar2img[i]` 已包含从该关键帧到该相机曝光时刻的自车运动。每个 BEV 参考点先撤销 `A`，经 `ego2img` 投影和透视除法，再施加本相机的 `img_aug_matrix`，采样结果写回原查询格。[坐标变换](datasets/transforms.py) · [图像投影](models/encoders/view_transform.py)

未增强的共享 BEV 和 Occ3D 源标签使用同一车体系，`bev2ego` 为 4 × 4 单位阵。撤销 BEV 增强后，Occ 语义和可见性使用同一源体素索引。地图用关键帧的 `ego2global` 确定车身平面在全局 XY 上的投影。检测框以该时刻的车体系返回。官方 nuScenes JSON 以全局坐标输出，类别距离在 LiDAR 采集时刻的自车 XY 平面筛选。[Occ3D 发布方的样本位姿](https://github.com/Tsinghua-MARS-Lab/CVT-Occ/blob/main/tools/data_converter/nuscenes_occ_converter_own.py#L237-L269) · [占用标注](datasets/occ_data.py) · [地图标注](datasets/map_data.py) · [检测导出](evaluation/detection_metric.py)

nuScenes 的原始检测框在全局系直立。MMDetection3D v2 存储框在 LiDAR 系的 `yaw_pitch_roll[0]` 以及全局水平速度投到 LiDAR XY 的两个分量。加载时用 LiDAR 的全局航向还原框的全局航向，用标定反解速度，再把这两个水平向量投到参考自车 XY。导出时撤销 BEV 增强并反解该投影，得到全局直立框朝向和全局水平速度。这个处理保留了车身俯仰和侧倾时的方向关系。[v2 标签来源](https://github.com/open-mmlab/mmdetection3d/blob/main/tools/dataset_converters/nuscenes_converter.py#L226-L255) · [训练变换](datasets/transforms.py) · [检测导出](evaluation/detection_metric.py)

## 验证

```bash
uv run --locked pytest -q bevformer_pillars/tests
```

坐标回归覆盖两路增强的独立或组合变换、历史点云配准、裁剪边界内外的投影、旧版整图输入的补边屏蔽，以及矩形网格上四根子柱与一个相机格的对应关系。点云测试另外覆盖 80 m 前界、非整数比例的面积权重及其反向传播。[对齐测试](tests/test_alignment.py) · [柱网格测试](tests/test_pillars.py)

配置测试覆盖三个任务头的八种开关组合、训练标签和评估器选择。权重测试用本地合成检查点验证两路独立加载、部分匹配和失败重试。端到端测试覆盖联合损失、反向传播和预测。MMDetection3D 示例数据可用时，还会使用同一真实帧的六路相机标定和点云执行推理。[配置测试](tests/test_config.py) · [权重测试](tests/test_pretrained.py) · [端到端测试](tests/test_fusion.py)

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
