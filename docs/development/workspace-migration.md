# 服务器 workspace 迁移 dry-run

预检根分区使用率 99%，约 12 GiB 可用。历史 SQLite 有 WAL 文件，旧报告树还包含 Git 工作树。本轮 Cora YAML 显式指向原部署路径，所有实际运行目录原位保留。

| 当前 | 计划 |
| --- | --- |
| `assets/models` | `workspace/models` |
| `data` | `workspace/data` |
| `graph_builds` | `workspace/graphs` |
| `experiments` | `workspace/experiments` |
| `reports` | `workspace/reports` |
| `incoming` | `workspace/incoming` |
| `logs`、`run` | `workspace/runtime/logs`、`workspace/runtime/run` |
| 新公开 YAML | `workspace/config` |
| `private`、两个 venv、`.git`、`vendor` | 保留 |

路径迁移前先核对活动任务和备份空间。历史 SQLite 使用只读连接和在线备份，验证完整性、文件校验值和路径依赖。工作树用 Git 命令操作。切换优先改 YAML 路径，回退还原 YAML 指向及对应 Git 提交。历史 ID、清单和 manifest 保持原样。
