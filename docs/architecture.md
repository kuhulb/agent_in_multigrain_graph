# V4.5.1 项目架构

```text
multigrain/
  api.py / cli.py       CLI、Notebook 共用入口
  graph/               原图、粗化、摘要、嵌入与 ready 图读取
  retrieval/           PPR、缓存、设置及候选排序
  agent/               提示、协议、状态、工具、上下文及多轮交互
  experiment/          固定目标计划、并发、恢复和独立进程
  evaluation/          历史评估、用量、时间和离线诊断
  infra/               配置、文件、锁、SQLite、模型请求及计时
configs/               完整默认 YAML、Cora 覆盖与空连接模板
notebooks/             五本安全默认的研究 Notebook
requirements/          主依赖、粗化依赖及可选 Notebook 依赖
scripts/               数据准备和服务器运维
tests/                 单元、集成、历史回归和计时测试
```

| 修改内容 | 位置 |
| --- | --- |
| 语义、PPR 数值及融合顺序 | `multigrain/retrieval/ranking.py`、`ppr.py` |
| PPR 生命周期与并发 | `multigrain/retrieval/cache.py` |
| 合法候选、Top-k 及交付 | `multigrain/agent/state.py`、`tools.py` |
| 提示、Schema 和参数规范化 | `multigrain/agent/prompts.py`、`protocol.py` |
| 上下文重放及多轮回滚 | `multigrain/agent/context.py`、`loop.py` |
| 目标清单、并发及独立进程 | `multigrain/experiment/plan.py`、`runner.py`、`control.py` |
| 用量、持久化和时间边界 | `multigrain/infra/llm.py`、`storage.py`、`timing.py` |
| 成本与离线诊断 | `multigrain/evaluation/costs.py`、`diagnostics.py` |

Stage 1 与 Stage 2 通过 ready 图衔接。PPR 只接受图、固定目标及合法候选，在任务内按需复用，每次调度独立冷启动，PPR 向量按检索方法、实验模式和重复编号隔离，组内按图、粒度、重启节点及数值设置复用。Agent 循环把可见状态和工具事件一起提交。已交付关系字典中存在来源键即完成，合法空池保存空列表。试打包访问克隆状态。评估在只读 SQLite 快照上计算，产物写入独立评估目录。

旧 `main.py`、`build_coarse_graph.py` 和 `evaluate.py` 为薄 CLI 转发。旧 `experiment_io.py` 与 `retrieval.py` 的实现已迁入包。V4.2 基线为 `eec5c35`，纯迁移为 `91bf1ce`，规则变更为 `4356821`。
