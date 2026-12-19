# ClauseGuard · 保险条款问答

**Python · FastAPI · LangGraph · BM25 · Milvus**

用户选定保单版本后，可以查询保障范围、等待期和理赔材料，并对照原文页码核实答案。涉及个人理赔进度或赔付决定时，系统提示用户向业务人员核实。

[本地运行](docs/quickstart.md) · [系统架构](docs/architecture.md) · [评测报告](docs/evaluation.md) · [作品集](https://github.com/longevitywxz/rag-agent-portfolio)

## 操作演示

同一位用户先问「住院需要哪些材料」，再问「我的理赔材料今天收齐了吗」。前一个问题可以查条款，后一个需要查询个人业务记录。

![离线演示，展示材料清单、原文引用和个人进度查询的处理方式](docs/assets/demo.gif)

*离线演示使用构造条款，无需模型密钥。*

## 如何避免引用正确、结论却不完整

| 风险 | 实现 |
| --- | --- |
| 新版条款混入旧保单回答 | [v2](data/insurance/detailed/teach-med-01-v2.md) 新增特定门诊保障。[v1](data/insurance/detailed/teach-med-01-v1.md) 用户提问时，[检索模块](app/business/insurance_retrieval.py)在对应版本内融合关键词和向量候选，回取父章节后重排。 |
| 模型只引用赔付比例，漏掉上一页的适用条件 | [证据组织模块](app/business/insurance_evidence_structure.py)把条件与比例合为一个候选，保留两处页码。[引文校验](app/services/answer_contract.py)核对引用来源和原文。 |
| 证据不足时反复检索 | [LangGraph 工作流](app/business/insurance_collaboration_graph.py)由顾问生成回答、核验角色检查条件与引用，并限制补检与退回次数。 |

## 评测

[Qwen 专项测试](reports/live-smoke.json)覆盖两个构造版本，**6/6** 用例通过对应的回答状态、来源版本和材料项检查。其中个人进度查询直接返回人工核实提示，未调用模型。

[历史跨页实验](https://github.com/longevitywxz/rag-agent-portfolio/blob/main/docs/insurance-quality-20261203-r3.md)使用另一组资料。调整证据组织后，同一道跨页题重复测试从 2/3 次通过提高到 3/3 次，独立新题仍只通过 1/4。

[离线启动与模型配置](docs/quickstart.md) · [证据组织测试](tests/test_insurance_evidence_structure.py) · [数据来源与许可](docs/source-and-license.md)
