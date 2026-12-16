# 保险顾问 Agentic RAG · ClauseGuard

[作品集](https://github.com/longevitywxz/rag-agent-portfolio) · [操作演示](#操作演示) · [本地运行](docs/quickstart.md) · [架构](docs/architecture.md) · [评测](docs/evaluation.md) · [CI](https://github.com/longevitywxz/insurance-agentic-rag/actions/workflows/ci.yml) · [MIT](LICENSE)

面向等待期、续保和理赔材料咨询。用户确认产品版本后，系统查找对应条款，核验赔付条件和材料清单，返回带页码的解释。个人理赔进度需要通过业务渠道核实。

## 操作演示

**同一份条款能回答哪些问题？** 选择教学条款 v1，先问「住院需要哪些材料」，对照回答和原文出处。再问「我的理赔材料今天收齐了吗」，看系统如何说明个人进度的查询限制。

![住院材料查询、条款引用与个人进度查询边界](docs/assets/demo.gif)

约 14 秒 · 本地离线模式 · 构造教学条款 · [查看原图](docs/assets/demo.gif) · [在本机复现](docs/quickstart.md) · [查看评测范围](docs/evaluation.md)

<details>
<summary>查看静态截图</summary>

下图来自本项目的本地离线验收：创建账号、导入教学资料、按版本咨询、展示原文。离线输出不代表真实模型质量。

![保险顾问实际运行截图](docs/assets/screenshot.png)

</details>

## 从问题到原文

1. **整理条款**　[版面解析](app/services/pdf_layout.py)按位置区分正文、侧栏和脚注，[导入流程](app/business/insurance_pdf.py)保留来源与版本。
2. **定位证据**　[检索](app/business/insurance_retrieval.py)融合 BM25 和向量候选，命中子块后回取同版本父章节并重排。
3. **约束选证**　[证据组织](app/business/insurance_evidence_structure.py)把跨页前提与比例放进同一个选项。[引文校验](app/services/answer_contract.py)核对来源和原文。
4. **生成与复核**　[LangGraph 工作流](app/business/insurance_collaboration_graph.py)限制补检和退回次数。前端通过 SSE 展示进度，持久化检查点保存执行状态。

<details>
<summary>展开业务流程图</summary>

![业务流程图](docs/assets/cover.svg)

</details>

## 评测与复现

| 检查范围 | 结果与限制 |
| --- | --- |
| [公开版 Qwen 专项](reports/live-smoke.json) | 两个构造版本，6/6 通过状态、来源与材料规则检查。只覆盖这些用例。 |
| [历史条款实验](https://github.com/longevitywxz/rag-agent-portfolio/blob/main/docs/insurance-quality-20261203-r3.md) | 42 份官方条款共 990 页。跨页题重复通过 2/3 → 3/3，材料题 0/3 → 3/3。独立新题仍为 1/4。 |
| [独立索引实验](https://github.com/longevitywxz/rag-agent-portfolio/blob/main/docs/performance.md) | Amazon ESCI 10 万商品、512 条查询。FLAT → IVF_SQ8，搜索 P95 25.71 → 4.31 ms，Top 10 ID 平均重合率 98.48%。仅计向量搜索。 |

安装依赖后，在仓库根目录检查版面解析与证据组织，无需模型密钥。

```sh
python -m pytest -q tests/test_pdf_layout.py tests/test_insurance_evidence_structure.py
```

[评分口径与失败记录](docs/evaluation.md) · [完整测试目录](tests/)

## 快速开始

需要 Python 3.12。完整的 Windows、容器和真实模型配置见[启动说明](docs/quickstart.md)。

```sh
pip install -r requirements.txt
# Linux / macOS
RAG_MODE=offline uvicorn app.web:app --host 127.0.0.1 --port 18082
```

Windows PowerShell 先执行 `$env:RAG_MODE='offline'`，再执行同一条 `uvicorn` 命令。

另开终端启动独立前端：

```sh
python -m scripts.serve_frontend --port 5173 --api-port 18082
```

打开 **http://127.0.0.1:5173**，创建本地账号，点击“导入构造教学条款”，再开始咨询。

## 代码目录

| 目录 | 负责什么 |
| --- | --- |
| `app/business/` | 产品版本、咨询、证据、状态图与恢复 |
| `app/services/` | PDF解析、检索、模型与存储适配 |
| `frontend/` | 独立页面，包含资料导入和咨询入口 |
| `evaluation/` | 固定专项与可选付费复验入口 |
| `tests/` | 正常、失败、权限、版本与恢复检查 |
| `docs/`、`reports/` | 运行方法、架构、结果与限制 |

## 文档与参与

[架构与文件讲解](docs/architecture.md) · [学习顺序](docs/learning.md) · [改进记录](CHANGELOG.md) · [下一步](docs/roadmap.md) · [参与贡献](CONTRIBUTING.md) · [安全说明](SECURITY.md)

本项目解释资料，不执行投保、核保、核赔或个人报价。自写实现使用MIT许可；未分发的课程实现、商业PDF和上传资料不在该许可内。[来源与许可边界](docs/source-and-license.md)

另一个项目：[Aftercare 售后工单 Agent Harness](https://github.com/longevitywxz/aftercare-agent-harness)，重点是建议进入业务流程后的异步处理、确认与恢复。
