# V4.5.1 服务器目录迁移

模型、数据集、图产物、实验、报告和运行目录已在同一文件系统内迁入 ignored 的 `workspace/`。历史实验的原始清单和配置保留原样。

| 旧路径 | 当前路径 |
| --- | --- |
| `assets/models/` | `workspace/models/` |
| `data/` | `workspace/data/` |
| `graph_builds/` | `workspace/graphs/` |
| `experiments/` | `workspace/experiments/` |
| `reports/` | `workspace/reports/` |
| `incoming/` | `workspace/incoming/` |
| `logs/` | `workspace/runtime/logs/` |
| `run/` | `workspace/runtime/run/` |
| `private/` | `workspace/private/` |

`multigrain/infra/paths.py` 统一解析旧相对路径和项目内旧绝对路径，项目外路径仍直接使用。YAML、CLI、Notebook 和维护脚本共用此解析规则。旧 Git 工作树经 Git 注销，独立验收记录留在报告目录。原有两个主虚拟环境保留原路径，已退役的独立 JupyterLab 环境由主环境 ipykernel 取代。
