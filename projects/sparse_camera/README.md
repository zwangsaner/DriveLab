# Sparse Camera

六路相机共享 ResNet-50 和两层图像特征。检测、在线矢量地图和占用三个分支直接投影查询点取样，全程不构建稠密 BEV 特征。推理只读图像、标定和时序元数据。训练可用关键帧 LiDAR 做深度监督。

[主配置](configs/sparse_camera_r50_mdc610.py) · [范围和类别](configs/task_ranges.py) · [网络实现](models/sparse_camera.py) · [部署设计与验证](../../docs/deployment.md)

| 任务 | 自车坐标范围，单位为米 | 查询配置 |
| --- | --- | --- |
| 3D 检测 | X [-30, 80)，Y [-30, 30)，Z [-1, 5.4) | 768 个全域框和 132 个局部框 |
| 在线矢量地图 | X [-30, 80)，Y [-30, 30) | 64 条线，每条 20 点 |
| 近场 OCC | X [-10.2, 30)，Y [-10.2, 10.2)，Z [-2, 4.4) | 3,200 个 4³ 块，0.2 米，九类 |

## 运行

使用仓库的 Python 环境，在仓库根目录执行命令。运行 `python -m tools inspect sparse_camera mdc610` 可检查默认配置。时序数据、训练流程和指标由 [drivelab](../../drivelab/) 提供。默认输出路径沿用 `work_dirs/sparse_camera_mdc/`，以便继续使用已有的位置先验和权重。

准备 nuScenes v2 格式的 `nuscenes_infos_train.pkl`、`nuscenes_infos_val.pkl` 和原始相机图像。地图训练与评估需要 `maps/expansion`。OCC 需要 PanoBench nuScenes vs_0.2 标签。开启深度监督时还需 `samples/LIDAR_TOP` 点云。图像主干默认读取 torchvision ImageNet V1 权重。

```bash
export NUSCENES_ROOT=data/nuscenes
export PANOBENCH_OCC_ROOT=data/canonical_occ/panobench_nuscenes/vs_0.2
cfg=projects/sparse_camera/configs/sparse_camera_r50_mdc610.py
out=work_dirs/sparse_camera_mdc

# 可选。只从训练集生成 OCC 初始位置统计
python -m projects.sparse_camera.tools.analyze_occ_capacity "$PANOBENCH_OCC_ROOT" \
    --train-prior "$out/occ_train_counts.npy" --workers 8

python -m projects.sparse_camera.tools.train "$cfg"
python -m projects.sparse_camera.tools.test "$cfg" "$out/epoch_20.pth"
```

训练时追加 `--cfg-options model.sparse_depth_head=None` 可关闭深度监督和点云读取。按需将 `model.bbox_head`、`model.map_head` 或 `model.occ_head` 设为 `None` 关闭对应任务。评估部分任务时，使用该次训练在输出目录保存的配置。仅在图像上做裁剪、翻转和颜色增强，OCC 标签直接从对齐的自车系窗口读取。

## Trackio 训练预览

训练默认启用 [TrackioHook](../../drivelab/engine/trackio_hook.py)，记录总损失、分任务损失和分类别验证指标。每轮验证结束时，主进程汇总各卡的实际预测，展示按验证集索引均匀选取的 **10 个固定样本**。不足 10 个时展示全部。预览跟随验证频率，无需额外推理。

- **检测与建图 3D**　`visuals/det_map_ground_truth_3d` 和 `visuals/det_map_prediction_3d` 分别显示真值和预测，使用同一帧按高度着色的 LiDAR 点云、空心检测框和地图线。仅在主进程渲染选中帧时从验证集补读关键帧点云，按标定转换到自车系。模型推理仍然只使用相机输入。若缺少点云文件，仍显示检测框和地图线。
- **独立占用体素**　[体素对照图](../../drivelab/visualization/voxel_vis.py) `visuals/occupancy_voxels` 将真值和预测左右并排，显示单帧前景 IoU、召回率和体素尺寸。蓝色箭头表示自车朝向，距离每 10 m 标注一次。黄色检测框仅保留中心在占用范围内的目标，背面三条边用虚线表示。[交互视图](../../drivelab/visualization/vis_3d_cam.py) `visuals/occupancy_ground_truth_3d` 和 `visuals/occupancy_prediction_3d` 复用原始网格的外表面与光照，忽略空闲和未观测体素。
- **检测与在线建图**　[组合 BEV](../../drivelab/visualization/bev_vis.py) `visuals/multitask_bev` 在同一自车坐标系叠加检测框和地图线，虚线框标示占用范围。`visuals/camera_projection` 仅投影检测框和地图线，前后三路各成一组，每个视角的真值和预测上下对齐。仅启用占用任务时会跳过相机图。
- **全景 3D**　`visuals/ground_truth_3d` 和 `visuals/prediction_3d` 展示检测框、地图线和六路相机视锥纹理。体素保留在独立的近场场景中。
- **分任务诊断**　`visuals/detection_bev` 和 `visuals/vector_map_bev` 保留各自的空间范围。`visuals/occupancy_bev` 展示语义俯视图、误差分布、高度剖面和活跃块数。

在 Trackio 的 **Media & Tables → 3D Objects** 中点击对应的 GLB 卡片。左键拖动旋转，右键拖动平移，滚轮缩放。点击 **Reset camera** 恢复初始视角，**Fullscreen** 进入全屏。

首个样本使用上述名称，其余样本追加 `_idx<验证集索引>`，方便跨轮比较。三任务全部开启时，默认每轮验证为 10 个样本生成 60 张 PNG 和 60 个 GLB，保存在 `$out/trackio_previews/epoch_<epoch>_iter_<step>/`。

`vis_3d` 控制体素对照图和全部 GLB。设置 `vis_det_map_3d=False` 可单独关闭检测建图点云视图及其额外读盘。`vis_camera_proj` 控制六路相机，`vis_bev` 控制组合 BEV 和分任务诊断图。各视图共用检测与地图预测阈值 `score_thr=0.25`。

训练命令可追加 `--cfg-options default_hooks.trackio.preview_count=4` 调整数量。指定 `--cfg-options 'default_hooks.trackio.preview_indices=[0,100,500]'` 时优先使用这些索引和顺序。设置 `default_hooks.trackio.save_previews=False` 仅保留 Trackio 中的媒体，`default_hooks.trackio.vis_validation=False` 仅记录标量，`default_hooks.trackio.enable=False` 关闭 Trackio。

在另一个终端启动面板，打开 `http://127.0.0.1:7864`。自定义工作目录时，将 `--store` 改为训练日志中显示的 `store` 目录。

```bash
python -m projects.sparse_camera.tools.track_training --store work_dirs/trackio --project sparse-camera show
```

## 测试与导出

```bash
python -m pytest -q projects/sparse_camera/tests
python -m projects.sparse_camera.tools.export_sparse_camera "$out/camera.onnx" \
    --config "$cfg" --checkpoint "$out/epoch_20.pth"
```

整图导出需要 ONNX 和 ONNX Runtime，要求三个任务头同时启用。未训练时可以将 `--checkpoint "$out/epoch_20.pth"` 换成 `--smoke` 来验证图转换。现有测试用 OM 只用于接口与编译验证。MDC 610 的 150 ms 为端到端目标，需在实板测量。

调整查询数量前，可使用[相机查询分析工具](tools/analyze_camera_queries.py)和[占用容量分析工具](tools/analyze_occ_capacity.py)检查训练集分布。
