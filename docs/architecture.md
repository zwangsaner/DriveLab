# 项目结构与接入

从仓库根目录运行 `python -m tools list`，可以看到已接入的项目、配置和可选工具。命令入口只读取 `projects/*/project.toml`，执行具体命令时再导入所选项目。

## 代码放在哪里

| 改动范围 | 位置 | 现有实现 |
| --- | --- | --- |
| 单个项目的模型、标签格式和任务组合 | `projects/<项目>/` | [融合模型的任务开关](../projects/bevformer_pillars/engine/task_runner.py)、[相机模型的任务开关](../projects/sparse_camera/engine/task_runner.py) |
| 跨项目的坐标系、投影、地图和时序处理 | `drivelab/geometry/`、`drivelab/datasets/` | [关键帧配对与采样](../drivelab/datasets/nuscenes/temporal.py)、[地图矢量编码](../drivelab/datasets/nuscenes/map_data.py) |
| 通用模型组件、指标和预览 | `drivelab/models/`、`drivelab/evaluation/`、`drivelab/visualization/` | [稀疏深度监督](../drivelab/models/sparse_depth_head.py)、[Trackio 钩子](../drivelab/engine/trackio_hook.py) |
| 通用训练设置和命令参数 | `drivelab/configs/`、`drivelab/engine/` | [运行配置](../drivelab/configs/runtime.py)、[训练和评估参数](../drivelab/engine/runner_cli.py) |
| 固定超参数、复现步骤和续训脚本 | [experiments/](../experiments/README.md) | 同一实验的配置与启动脚本放在一起 |

两个项目可以引用 `drivelab`，彼此独立。共用组件通过参数或子类接收项目差异。例如，两个项目共用地图裁剪和定长采样，融合模型另外生成栅格掩码。新增组件时，先在项目中实现，确认多个项目需要相同的行为后再提取共享部分。

## 接入新项目

以新增 `projects/my_model/` 为例。项目目录使用合法的 Python 包名，在包和各子包中放置 `__init__.py`。

1. 在 `models/` 和 `datasets/` 实现项目组件。在 `configs/small.py` 中组合模型、数据集和训练参数。MMEngine 纯 Python 配置可参考[共用运行配置的引入方式](../projects/sparse_camera/configs/_base_/runtime.py)。
2. 在 `engine/task_runner.py` 提供 `configure_task_data(cfg)`，根据任务头选择数据处理步骤和评估器，返回更新后的配置。让 Runner 的 `from_cfg` 也调用此函数，以便检查和实际运行使用同一套逻辑。
3. 在 `tools/train.py` 和 `tools/test.py` 暴露 `main(argv=None)`。可参考 [train.py](../projects/sparse_camera/tools/train.py) 和 [test.py](../projects/sparse_camera/tools/test.py)，将项目名和 Runner 传入公共函数。
4. 创建 `projects/my_model/project.toml`，写入可运行的配置。

```toml
[configs]
small = "small.py"
```

`[configs]` 的路径相对于项目的 `configs/`。可选的 `[experiments]` 路径相对于仓库的 `experiments/`，别名与普通配置共享。可选的 `[tools]` 把命令名映射到项目内的工具模块名，例如 `export = "export_model"` 会调用 `projects.my_model.tools.export_model.main(argv)`。已有内置命令保留给统一入口。

5. 在项目的 `tests/` 增加模型与数据测试。从仓库根目录检查配置和入口。

```bash
python -m tools list my_model
python -m tools inspect my_model small --experiment first_run
python -m pytest -q tests projects/my_model/tests
```

[命令测试](../tests/test_commands.py)会读取每个项目的清单，加载配置并检查工具入口。[目录测试](../tests/test_project_layout.py)检查共享代码和各项目的导入边界。

## 旧项目迁移

新代码使用 `projects.bevformer_pillars` 和 `projects.sparse_camera`。根目录保留两个同名兼容包以及指向新位置的 `configs/` 和 `tools/` 链接。历史配置仍可以解析旧类名，避免同一模型被 MMEngine 注册两次。修改实现时只改 `projects/` 下的源文件。

历史实验脚本已移入 `experiments/`。检查点、日志和位置先验保留原有路径。指定 `--experiment` 只改变本次输出目录，配置中指定的输入权重和先验路径保持原值。用已保存的配置继续运行时，如果输出目录与配置所在目录相同，新的配置快照会写进本次运行的时间戳目录。
