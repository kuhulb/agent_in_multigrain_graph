# V4.5.1 运行说明

服务器保留原有 `.venv/bin/python` 与 `.venv-louvain`。YAML 依次合并默认文件、实验覆盖和 CLI 或 Python 覆盖。映射深合并，列表整体替换。路径相对项目根，独立检出可显式设置 `--project-root`。正式 Cora 配置为 `configs/cora.yaml`，使用 `workspace/` 内的既有图、权重和 542 节点验证集清单。

```bash
.venv/bin/python -m multigrain preview --config configs/cora.yaml
.venv/bin/python scripts/model_service.py start
.venv/bin/python -m multigrain infer --config configs/cora.yaml
.venv/bin/python -m multigrain evaluate --config configs/cora.yaml --experiment EXISTING_RUN_ID
.venv/bin/python -m multigrain diagnose --config configs/cora.yaml --experiment EXISTING_RUN_ID --modes multi
.venv/bin/python -m multigrain retrieval --config configs/cora.yaml --target 0 --center F:0 -k 3
```

重新构图需显式选择独立 `build.id`，再执行 `python -m multigrain build --config …`。推理及能力检查会访问所配置模型服务。远端 API 模式仍需与部署匹配的缓存隔离报告。正式本地运行通过回环 `/v1/models` 核对模型修订、非 Thinking、上下文及 KV 隔离。本仓库的 P100 服务只保留一个按 `user_id` 隔离的 KV 缓存槽，切组会丢弃旧槽，组内连续请求可复用。探索性共享缓存须显式开启。纯语义对照使用 `retrieval.method: semantic` 和新的 run ID。

公开 YAML 保存模型生成设置，私有 profile 保存连接、身份及配额。示例见 `configs/remote_api.env.example`，部署路径为 `workspace/private/remote_api.env`（权限 600）。旧 `--env` 读取公开 env 和旧 profile，普通路径仍相对 env 文件目录。迁移旧检索名后必须使用新实验 ID。服务器历史 env 仍有退役的 `target_only`，可改用 YAML 或在独立公开配置中选择当前三种模式。旧 CLI 同样默认读取 Cora YAML。显式 `--env` 以及目标计划、数量、seed、split、实验 ID、能力检查参数继续可用。

## Notebook

五本 Notebook 可从仓库根或 `notebooks/` 打开。部署路径另设时使用 `MULTIGRAIN_PROJECT_ROOT`。在 VS Code Remote SSH 连接服务器并打开项目目录，打开 Notebook 后选择 **Python (Multigrain V4.5)**，对应项目 `.venv/bin/python`。它用同一主环境的 ipykernel。依赖列于 `requirements/requirements-notebook.txt`，无需单独的 JupyterLab。默认 Run All 只做预览或离线分析。短试跑请换成小型清单或清空 `dataset.target_plan` 并调低目标上限。

1. `01_build_graph` 查看参数、ready 图、超节点。显式确认后才构图。
2. `02_run_experiment` 可预览模型请求上限、确认短试跑或启动独立 Linux 子进程。进程身份、日志和公开配置快照位于 `workspace/config/launches/`。重连可查看状态，同 ID 恢复需显式选择并保持指纹一致。
3. `03_evaluate_results` 展示性能、累计 Token、时延及搜索成本，支持同节点配对。
4. `04_analyze_trajectories` 按实验组、目标和正确性查看动作及工具事件。
5. `05_analyze_retrieval` 固定候选池比较语义与 PPR，支持手动权重和可重建历史查询。

`exports/timing.jsonl` 与 SQLite 保存样本、HTTP 尝试和运行会话。端到端截止于业务结果提交，最后一笔计时记录写入在测量范围外。队列等待、恢复间隔、PPR 子阶段单列。混合组只有整场墙钟，历史缺失项为 N/A。

PPR 缓存按检索方法、实验组、repeat 隔离。manifest 和会话记录分别保存隔离口径和初始状态，恢复后的调度从空缓存开始。
