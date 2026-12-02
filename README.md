# 多粒度图上的智能体节点分类

V4.5.1 提供三种工具权限组 `fine_only`、`coarse_only`、`multi` 和两种检索方法 `semantic`、`semantic_ppr`。两种方法共用固定原始目标语义锚点与工具协议，默认以等权语义秩和 PPR 秩融合。

每个来源在完整合法候选池排序后截取 Top-k。已见节点占名额，只交付引用。成功后同操作同中心只能查询一次，粗邻居搜索与社区展开分别计算。

```bash
python -m multigrain --help
python -m multigrain preview --config configs/cora.yaml
python -m multigrain evaluate --config configs/cora.yaml --experiment EXISTING_RUN_ID
python -m multigrain retrieval --config configs/cora.yaml --target 0 --center F:0 -k 3
```

- [项目架构](docs/architecture.md)
- [YAML、CLI、Notebook 与恢复](docs/running.md)
- [配置变量对照](docs/development/config-mapping.md)
- [V4.5 版本变更](docs/development/v45-changes.md)
- [V4.5 历史验收](docs/development/v45-validation.md)
- [服务器目录与旧路径映射](docs/development/workspace-migration.md)

本服务器的 V4.5.1 实际验收记录位于 `workspace/reports/v451-acceptance.md`。
