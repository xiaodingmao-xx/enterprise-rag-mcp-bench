# 检索评测基线（首次）

日期：2026-07-27｜分支：`fix/audit-p1`｜提交：`cc02b11` 之后

这是本项目**第一次真正算出检索指标**。此前 golden set 的 `expected_chunk_ids` 与
`expected_sources` 全部为空数组，`eval_runner` 因此永远得到 `ground_truth=None`，
recall / precision / MRR / nDCG 一次都没有被计算过。

---

## 语料与配置

| 项 | 值 |
|---|---|
| 语料 | 仓库自身 5 个文档：`README.md`、`DEV_SPEC.md`、`docs/MCP_CLIENT_SETUP.md`、`docs/QUERY_KNOWLEDGE_HUB_MODES.md`、`docs/ENTERPRISE_RAG_BENCH_EVAL.md` |
| Chunk 总数 | 300（DEV_SPEC 233 / README 47 / MCP_CLIENT_SETUP 8 / QUERY_MODES 7 / ENTERPRISE 5）|
| 查询数 | 12（7 英文 + 5 中文）|
| 检索 | Dense + sqlite_fts5 稀疏 + RRF 融合，top_k=10 |
| Embedding | 1024 维（bailian/DashScope）|
| Rerank | 关闭（出厂默认）|
| 评测粒度 | 源文档级（`expected_sources`）|

复现方式：把上述 5 个文件摄取进某个集合，然后

```bash
python scripts/evaluate.py --collection <name> --top-k 10
```

---

## 结果

| 指标 | 值 |
|---|---|
| source_recall@10 | **0.875** |
| source_mrr@10 | **0.694** |
| source_ndcg@10 | **0.720** |
| source_precision@10 | 0.092 |

`precision@10` 天然偏低：每条查询的正确来源只有 1–2 个文档，而分母固定为 10，
理论上限约 0.1–0.2。这个指标在本设定下无参考价值，看 recall / MRR / nDCG。

### 逐条

| recall@10 | mrr@10 | 查询 |
|---|---|---|
| 1.00 | 0.50 | Which MCP tools does this server expose? |
| 1.00 | 1.00 | What is the difference between contexts mode and answer mode? |
| 1.00 | 1.00 | What is the default value of the mode parameter? |
| 1.00 | 1.00 | What URI scheme do the MCP resources use? |
| 1.00 | 1.00 | How do I configure this server in Claude Desktop? |
| **0.00** | **0.00** | **混合检索是怎么工作的？** |
| 1.00 | 0.50 | RRF 融合之后还有哪些重排选项？ |
| 1.00 | 0.50 | 任务队列支持哪些状态？ |
| 1.00 | 1.00 | EnterpriseRAG-Bench 评测怎么跑？ |
| 1.00 | 0.33 | 评测输出包含哪些指标？ |
| 1.00 | 0.50 | How do I get started with this project? |
| 0.50 | 1.00 | What is the overall architecture of the ingestion pipeline? |

---

## 观察

**1. 唯一的完全失败是一条中文查询。**「混合检索是怎么工作的？」recall@10 = 0，
即前 10 条里没有任何一条来自 README.md——而 README.md 第 47 行和第 62 行都直接
描述了混合检索。P0-1 修复的正是中文稀疏检索，这条说明中文链路仍有残余问题，
值得单独排查（怀疑是 DEV_SPEC 的 233 个 chunk 在数量上淹没了 README 的 47 个）。

**2. 语料严重不均衡。**DEV_SPEC.md 独占 300 个 chunk 中的 233 个（78%），
其余四个文档合计仅 67 个。这会系统性地把检索结果拉向 DEV_SPEC，也是多条查询
MRR 只有 0.33–0.50 的原因：正确文档进了 top-10，但排在 DEV_SPEC 的片段之后。

**3. 尚未测量的部分。**rerank 默认关闭，本基线是关闭状态下的数字。打开
Cross-Encoder 重排后重跑，是验证「粗排召回 + 精排重排」这一卖点的第一个可比对照。

---

## 后续可比对照

同一 golden set 可直接用于以下消融，都是简历上能写出数字的对照组：

1. dense-only / sparse-only / hybrid → 验证 RRF 融合是否真的有增益
2. rerank 开 vs 关 → 验证 Cross-Encoder 的实际贡献
3. 中文查询单独统计 → 追踪中文链路的修复效果
4. 语料均衡后重跑 → 隔离出「文档长度失衡」这一混杂因素
