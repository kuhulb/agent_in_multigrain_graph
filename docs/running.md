# V4.5 运行说明

服务器保留原有 `.venv/bin/python` 与 `.venv-louvain`。YAML 依次合并默认文件、实验覆盖和 CLI 或 Python 覆盖。映射深合并，列表整体替换。路径相对项目根，独立检出可显式设置 `--project-root`。现有 Cora 使用 `configs/cora.yaml` 直接读取原图与数据路径，新部署可继承 `workspace/` 布局。

```bash
.venv/bin/python -m multigrain preview --config configs/cora.yaml
.venv/bin/python -m multigrain infer --config workspace/config/run.yaml --experiment-id NEW_RUN_ID
.venv/bin/python -m multigrain evaluate --config configs/cora.yaml --experiment EXISTING_RUN_ID
.venv/bin/python -m multigrain diagnose --config configs/cora.yaml --experiment EXISTING_RUN_ID --modes multi
.venv/bin/python -m multigrain retrieval --config configs/cora.yaml --target 0 --center F:0 -k 3
```

重新构图需显式选择独立 `build.id`，再执行 `python -m multigrain build --config …`。推理及能力检查会访问所配置模型服务。Stage 2 延续 V4.2 缓存验收要求，正式运行需要已验证缓存隔离报告。探索性共享缓存须显式开启，当前本地 Stage 2 仍受该验收入口约束。

公开 YAML 保存模型生成设置，私有 profile 保存连接、身份及配额。示例见 `configs/remote_api.env.example`，部署路径 `private/remote_api.env` 保持原位。旧 `--env` 读取公开 env 和旧 profile，普通路径仍相对 env 文件目录。迁移旧检索名后必须使用新实验 ID。服务器历史 env 仍有退役的 `target_only`，可改用 YAML 或在独立公开配置中选择当前三种模式。旧 CLI 的目标计划、数量、seed、split、实验 ID 和能力检查参数继续可用。

## Notebook

五本 Notebook 可从仓库根或 `notebooks/` 打开。部署路径另设时使用 `MULTIGRAIN_PROJECT_ROOT`。选用可导入主环境依赖的 Jupyter kernel，可选依赖列于 `requirements/requirements-notebook.txt`。默认 Run All 只做预览或离线分析。

1. `01_build_graph` 查看参数、ready 图、超节点。显式确认后才构图。
2. `02_run_experiment` 可预览模型请求上限、确认短试跑或启动独立 Linux 子进程。进程身份、日志和公开配置快照位于 `workspace/config/launches/`。重连可查看状态，同 ID 恢复需显式选择并保持指纹一致。
3. `03_evaluate_results` 展示性能、累计 Token、时延及搜索成本，支持同节点配对。
4. `04_analyze_trajectories` 按实验组、目标和正确性查看动作及工具事件。
5. `05_analyze_retrieval` 固定候选池比较语义与 PPR，支持手动权重和可重建历史查询。

`exports/timing.jsonl` 与 SQLite 保存样本、HTTP 尝试和运行会话。端到端截止于业务结果提交，最后一笔计时记录写入在测量范围外。队列等待、恢复间隔、PPR 子阶段单列。混合组只有整场墙钟，历史缺失项为 N/A。
