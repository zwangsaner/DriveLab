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
python -m projects.sparse_camera.tools.track_training show
python -m projects.sparse_camera.tools.test "$cfg" "$out/epoch_20.pth"
```

训练默认启用 `TrackioHook`（[实现](engine/trackio_hook.py) · [3D 与相机投影](../../drivelab/visualization/vis_3d_cam.py)），自动记录总损失与分任务损失、核心及分类别验证指标，并在每次验证时将三任务叠加的六路环视相机 3D 投影对比图（`visuals/camera_projection`）、内嵌六路相机视锥纹理画面的可旋转交互式 3D 场景（`visuals/ground_truth_3d`、`visuals/prediction_3d`）以及各任务原生范围的 2D BEV 对比图（`visuals/detection_bev`、`visuals/vector_map_bev`、`visuals/occupancy_bev`、`visuals/multitask_bev`）写入 `work_dirs/trackio` 与 `$out/trackio_previews/`。追加 `--cfg-options default_hooks.trackio.enable=False` 可关闭 Trackio 记录。

训练时追加 `--cfg-options model.sparse_depth_head=None` 可关闭深度监督和点云读取。按需将 `model.bbox_head`、`model.map_head` 或 `model.occ_head` 设为 `None` 关闭对应任务。评估部分任务时，使用该次训练在输出目录保存的配置。仅在图像上做裁剪、翻转和颜色增强，OCC 标签直接从对齐的自车系窗口读取。

## 测试与导出

```bash
python -m pytest -q projects/sparse_camera/tests
python -m projects.sparse_camera.tools.export_sparse_camera "$out/camera.onnx" \
    --config "$cfg" --checkpoint "$out/epoch_20.pth"
```

整图导出需要 ONNX 和 ONNX Runtime，要求三个任务头同时启用。未训练时可以将 `--checkpoint "$out/epoch_20.pth"` 换成 `--smoke` 来验证图转换。现有测试用 OM 只用于接口与编译验证。MDC 610 的 150 ms 为端到端目标，需在实板测量。

调整查询数量前，可使用[相机查询分析工具](tools/analyze_camera_queries.py)和[占用容量分析工具](tools/analyze_occ_capacity.py)检查训练集分布。
