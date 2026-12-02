# 多粒度图上的智能体节点分类

在文本属性图上，让大模型按需收集证据并完成节点分类。`multi` 先读目标论文和所属超节点。粗图优先是减少细粒度访问的提示策略，模型从首轮起可查询已见的粗细节点或展开已见社区，也可直接提交。粗图保留的是压缩后的邻域信息，分类效果需经实验验证。

## 实验思路

V4.2 Stage 2 比较 `fine_only`、`coarse_only` 和 `multi`。各组使用同一份固定节点清单、原有 Stage 1 图产物和类别映射，各自维护独立对话及检索状态。

- `fine_only` 的初始输入包含目标文本及原图度数，`coarse_only` 包含目标文本及所属超节点证据，`multi` 同时接收两类初始证据。
- 模型通过 `search_neighbors` 查询一跳邻居，通过 `expand_community` 展开社区，通过 `predict` 提交类别。两个搜索工具统一使用 `{"search":[["C:12",3]],"reason":"..."}`，预测使用 `{"prediction":"3","reason":"..."}`。Schema 将 reason 放在最后，实际生成顺序自由。模型只接收当轮可用的工具。
- 参数解析接受文档规定的无歧义旧格式。原始响应和参数完整保存，兼容动作在写入新一轮有效历史前转为标准二元数组。列表内结构错误按位置反馈，能理解的查询仍按原权限和预算执行。缺失或冲突的整体搜索意图触发有限回滚修复。
- 连续两轮重复相同非法动作且没有执行进展时，回滚第二轮并给出一次临时修复机会。修复仍重复时，在剩余轮次、请求及容量允许范围内进入仅预测路径。已见引用披露的新关系属于有效执行。
- 邻居与成员按来源排序及续取。各来源独立使用 Agent 指定的 `k`，已见节点占用 `k`，默认只显示引用。容量不足时，每个来源只交付排名前缀。
- 工具反馈按查询来源分组，正文原样逐行缩进。Stage 2 仍读取项目现有的论文式构图产物，其他数据集须先生成兼容的产物。
- SQLite 保存原始脱敏响应、按原顺序序列化的请求、有效工具轨迹和失败记录。致命协议错误回滚到最近有效状态，并给出一次临时重试提示。评估可只读打开旧版实验数据库。

## 文件与运行

| 文件 | 用途 |
| --- | --- |
| `build_coarse_graph.py` | 独立构图阶段 |
| `main.py` | 智能体搜索与推理 |
| `evaluate.py` | 独立评估，可对少量节点评分 |
| `experiment_io.py` | 配置、持久化和模型请求 |
| `retrieval.py` | 候选排序、PPR 与缓存 |
| `scripts/` | 数据准备、环境安装和本地模型服务 |

三个阶段分别启动。

```bash
python build_coarse_graph.py --env experiment.env
python main.py --env experiment.env
python evaluate.py --env experiment.env
```

配置从 `experiment.env.example`、`models.env.example` 和 `remote_api.env.example` 准备。实验参数与模型配置分开，两阶段各自支持本地模型或外部 API。远端模型名、地址和密钥放在 `private/remote_api.env`。Python 主环境使用 3.11，环境依赖见锁文件。

`AGENT_MAX_GRAPH_TOOL_CALLS` 按实际执行的逻辑子查询扣减。`AGENT_MAX_SEARCH_CALLS_PER_ROUND` 合并限制当轮所有原生工具调用的子查询总数。`AGENT_MAX_MODEL_ROUNDS` 包含预留的最终预测轮。最终轮、预算耗尽、无可检索候选或上下文需要收缩时只披露 `predict`。

### V4.2 检索配置

在 `experiment.env` 中设置 `AGENT_RETRIEVAL_MODE`。该设置独立于控制工具权限的 `AGENT_MODES`。三个模式均以原始目标节点的文本向量计算余弦相似度。

| 值 | 排序 |
| --- | --- |
| `legacy` | V4.1 原有目标余弦排序，平分按数字节点 ID 升序 |
| `target_semantic` | 原始目标余弦排序，在当前三种操作上与 `legacy` 等价 |
| `target_ppr`（默认） | 按来源对完整合格候选池的余弦和 PPR 分别做平均名次归一化，再加权排序及截取前 `k` |

细图邻居和社区成员使用以目标节点重启的全局细图 PPR。粗图邻居使用以目标所属超节点重启的粗图 PPR。默认配置为 `AGENT_RETRIEVAL_SEMANTIC_WEIGHT=0.7`、`AGENT_RETRIEVAL_NORMALIZATION=rank`、`AGENT_RETRIEVAL_PPR_RESTART_PROBABILITY=0.15`、`AGENT_RETRIEVAL_PPR_TOLERANCE=1e-8` 和 `AGENT_RETRIEVAL_PPR_MAX_ITERATIONS=300`。稀疏转移矩阵按需构建。任务内部复用 PPR 向量，同一运行的并发任务共享有界缓存。默认无权。设 `AGENT_RETRIEVAL_PPR_USE_EDGE_WEIGHTS=true` 可使用粗图的跨社区边计数。融合平分时依次比较原始余弦、原始 PPR 和数字节点 ID。

`manifest.json` 保存生效检索配置，`exports/trajectory.jsonl` 的 `retrieval` 记录每项查询的候选数、交付顺序、原始分数、融合分数与 PPR 缓存和耗时。预处理、PPR 计算、排序和模型请求单独计时。检索失败会标记样本。`AGENT_RETRIEVAL_DEBUG_CANDIDATES=true` 可在内部轨迹记录完整候选排名。默认模型只看到已有的余弦相似度。`target_ppr` 设 `AGENT_RETRIEVAL_EXPOSE_STRUCTURAL_SCORES_TO_AGENT=true` 后，工具反馈额外显示候选池内的 PPR 归一化秩。

为每种检索设置使用独立的 `EXPERIMENT_ID`，通过 `python main.py --env experiment.env --experiment-id <新ID>` 启动获准的运行。可沿用已有 Stage 1 产物和目标清单。切换排序模式、权重或其他检索配置时使用新的 ID，历史实验仍可经独立评估入口只读打开。

### V4.0 缓存隔离

正式运行前，在公开实验配置设置 `AGENT_CACHE_ISOLATION_REPORT`，指向同一部署的实测报告。当前实现使用 DeepSeek 顶层 `user_id`。每个新实验生成一个持久化随机命名空间，各模式固定使用其子命名空间。启动能力检查另用 probe 命名空间。服务端可能按 `user_id` 调度和限速。

报告 JSON 需要以下字段：

- `mechanism` 为 `deepseek_user_id`。
- `deployment_sha256` 为该部署在同一模型配置下的脱敏 fingerprint。未更换部署时，可从既有 manifest 的 `deployment.profile_sha256` 取得。
- `provider_evidence` 记录实际部署支持及隔离保证的依据。
- `groups` 记录至少两组验证。每组使用从未用过的 `a_namespace` 和 `b_namespace`，在同一长前缀上依次执行 A 首次、A 重复、B 首次、B 重复。记录 `a_first`、`a_repeat`、`b_first`、`b_repeat` 各自的 `_hit` 和 `_miss` Token。两次首次请求的缓存命中数为零且 miss 为正，各自的重复请求至少有一次可确认的缓存命中。保留原始测量和服务端证据。

严格隔离运行默认要求有效报告。探索性 API 实验可以在独立的公开配置中设置 `AGENT_ALLOW_SHARED_CACHE=true`，使用新的实验 ID。若实际部署缺少有效报告，程序会在启动时发出共享缓存警告，并将探索性状态写入运行与评估配置。此时可将 `AGENT_CACHE_ISOLATION_REPORT` 指向原始失败报告，以便追溯其指纹。客户端仍为各模式发送各自的 `user_id`。跨组缓存可能影响实测 Token 开销、费用及耗时。

### V4.1 工具协议验收

`AGENT_SEARCH_SCHEMA_VARIANT=prefix_items` 为默认版本。若真实部署拒绝该 Schema 或不能生成正确二元数组，可将三个模式统一设置为 `simplified`，并使用独立实验 ID，保留失败探测记录。探测验证单节点、同工具批量、Multi 同轮粗细邻居与社区展开、以及仅预测路径。

`python main.py --env experiment.env --capability-only` 仅执行工具能力检查并保存记录。通过后，以相同配置和实验 ID 再运行入口，会复用已经持久化的能力结果，然后开始分类任务。实际修改 Schema 变体后使用新 ID。能力请求使用独立 probe 命名空间，用量与样本分别统计。

继续使用已有的目标清单并指定新实验 ID。以下命令适用于完成后端验证且获准启动的实验。

```bash
python main.py --env experiment.env --target-plan data/cora/eval_plans/cora_train100_seed234.json --experiment-id cora_train100_v42_target_ppr
python evaluate.py --env experiment.env --experiment-dir experiments/cora_train100_v42_target_ppr
```

导出样本预测、理由、工具调用与失败尝试，并汇报各模式准确率、Macro-F1、同节点配对指标、缓存 Token、逻辑查询数及耗时。服务端未提供的用量留空。理由异常统计将超过 1,000 字符的理由标记为长理由，日志保留全文。运行墙钟记录各次进入正式任务调度后的累计时间，API 尝试及 probe 用量另有记录。

当前构图阶段依赖另行提供的 Python 3.10 粗化模块，接口说明见 `vendor/README.md`。准备完成的粗图可以直接用于在线推理。

数据集、模型权重、私密配置、原始粗化模块和实验产物保存在运行环境中。仓库维护代码、测试和空白配置模板。
