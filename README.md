<div align="center">

# ClauseGuard 保险顾问

**同版本检索 · 条件完整性 · 原文核验 · 可恢复执行**

Evidence-bound insurance answers with version isolation.

[![本地体验](https://img.shields.io/badge/本地体验-无需密钥-236674?style=flat-square)](docs/quickstart.md)
[![操作演示](https://img.shields.io/badge/操作演示-查看动图-455A64?style=flat-square)](#操作演示)
[![评测报告](https://img.shields.io/badge/评测报告-结果与失败样例-286857?style=flat-square)](docs/evaluation.md)
[![Stars](https://img.shields.io/github/stars/longevitywxz/insurance-agentic-rag?style=flat-square&label=Stars&color=BD8734)](https://github.com/longevitywxz/insurance-agentic-rag/stargazers)
[![CI](https://github.com/longevitywxz/insurance-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/longevitywxz/insurance-agentic-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-487867?style=flat-square)](LICENSE)

[快速开始](docs/quickstart.md) · [架构与目录](docs/architecture.md) · [评测与限制](docs/evaluation.md) · [版本下载](https://github.com/longevitywxz/insurance-agentic-rag/releases) · [反馈问题](https://github.com/longevitywxz/insurance-agentic-rag/issues)

</div>

**ClauseGuard 是一个负责解释保险条款的顾问。** 用户提出等待期、保障范围或申请材料问题，系统在绑定产品版本内查原文、核对条件，并返回带出处的解释。静态条款查不到的个人理赔进度，不编造结果。

## 操作演示

**同一份条款能回答哪些问题？** 选择教学条款 v1，先问「住院需要哪些材料」，对照回答和原文出处。再问「我的理赔材料今天收齐了吗」，看系统如何说明个人进度的查询限制。

![住院材料查询、条款引用与个人进度查询边界](docs/assets/demo.gif)

约 14 秒 · 本地离线模式 · 构造教学条款 · [查看原图](docs/assets/demo.gif) · [在本机复现](docs/quickstart.md) · [查看评测范围](docs/evaluation.md)

<details>
<summary>查看静态截图</summary>

下图来自本项目的本地离线验收：创建账号、导入教学资料、按版本咨询、展示原文。离线输出不代表真实模型质量。

![保险顾问实际运行截图](docs/assets/screenshot.png)

</details>

- **本地体验：** 按[启动说明](docs/quickstart.md)运行，不需要模型密钥即可查看资料与处理流程。
- **真实模型：** 支持服务端配置 Qwen、Embedding 与 Reranker，调用会计费。
- **源码范围：** 自写前端与 Python 后端；公开版不依赖课程包，示例是构造教学条款。

## 它解决什么问题

![ClauseGuard 保险顾问业务流程示意](docs/assets/cover.svg)

| 业务中会遇到的问题 | 项目怎么处理 |
| --- | --- |
| 检索到相关段落，却漏了前提或材料 | 子块召回后回取同版本父章节，保留条件，并校验选中的原文证据 |
| 新版条款被套到旧保单 | 服务端绑定账号、产品和版本，模型不能自行更换范围 |
| 引用真实，但引用了错误流程 | 区分被问到的流程、规则与材料，校验来源及必要证据 |
| 解释过程中断，恢复时再次调用模型 | 持久检查点与请求摘要；结果未知的调用不自动重发 |
| 无法看出卡在哪一步 | SSE进度与按用户读取的执行摘要 |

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

## 架构与技术栈

```mermaid
flowchart LR
    A[用户问题与绑定版本] --> B[顾问选择只读工具]
    B --> C[子块混合召回]
    C --> D[同源父章节与重排]
    D --> E[核验角色与服务端证据校验]
    E --> F[解释、原文与待核实条件]
```

| 部分 | 实现 |
| --- | --- |
| 前端与接口 | 独立 HTML/CSS/JavaScript，FastAPI、Pydantic |
| Agent执行 | LangGraph、Tool Calling、顾问与核验角色、调用与循环上限 |
| 检索 | BM25、向量召回、父子块、Reranker；本地索引与Milvus适配 |
| 状态与恢复 | SQLAlchemy、SQLite/PostgreSQL、持久Checkpointer、请求幂等 |
| 模型 | Qwen兼容API、Embedding与重排适配，密钥只在服务端 |
| 交付 | pytest、GitHub Actions、Docker与独立Nginx前端 |

## 评测结果，连同失败一起公开

| 验收 | 本轮结果 | 怎么理解 |
| --- | --- | --- |
| 真实Qwen构造条款专项 | 6/6符合规则检查 | 小样本状态、来源版本与所选材料原文检查，不是整体业务准确率 |
| 程序检查 | 370项通过，4项跳过，143个子测试通过 | 程序执行检查数，不是模型业务题数量 |
| 干净环境交付 | GitHub Linux测试、镜像构建、容器启动健康检查通过 | 不代表已测出线上容量 |

长PDF多流程材料选择、混合事实与规则问题，以及未见文档上的完整性仍需改进。历史990页实验和十万向量实验单独列出，**不作为当前公开树的复现成绩**。

→ [查看题目、评分修正、请求计数和已知限制](docs/evaluation.md)

## 从哪个文件开始读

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
