# ClauseGuard · 保险顾问 Agentic RAG

Evidence-bound insurance answers with version isolation, controlled review and recoverable execution.

面向保险条款解释：让前提、结论和引用一起被核对。

[Quick start / 启动](docs/quickstart.md) · [Architecture / 架构](docs/architecture.md) · [Evaluation / 评测](docs/evaluation.md) · [Security](SECURITY.md) · [Contribute](CONTRIBUTING.md)

![Application screenshot](docs/assets/screenshot.png)

## Why this exists

Finding a related paragraph is not enough: a payout condition can span pages, and a true quotation can belong to the wrong process. This project keeps account, product, version and original evidence boundaries explicit.

## What you can run

- 产品版本咨询、文本PDF导入、原文选择与核验、持久状态和进度返回。
- 公开实现不需要课程源码。示例不代表真实保险合同。
- Independent frontend and API; local zero-cost mode; tests and GitHub Actions.
- Owner-scoped trace view; source/version guards; explicit failure and budget limits.

## Start locally

See [the short setup guide](docs/quickstart.md). Python 3.12. No API key is needed for the offline walkthrough.

```sh
pip install -r requirements.txt
RAG_MODE=offline uvicorn app.web:app --port 18082
```

Open another terminal for the independent frontend.
`python -m scripts.serve_frontend --port 5173 --api-port 18082`

## Evidence, not marketing numbers

Historical model experiments and current scripted checks are [reported separately](docs/evaluation.md).
Offline success is not a claim about model quality, customer repair outcomes or production capacity.
Known failures are retained. Paid model requests require explicit configuration.

## Repository map

| Directory | What to read |
| --- | --- |
| `app/business` | 业务边界、证据与执行图 |
| `app/services` | 解析、检索与模型适配 |
| `frontend` | 独立页面源代码，无密钥 |
| `tests` | 正常、失败、权限和恢复检查 |
| `docs` | 如何运行、如何验证、还有哪些缺口 |

## Scope

Not an insurer, underwriter or claim approval service.
This is an engineering portfolio and reusable learning base, not a claim of production readiness.
See [source boundaries](docs/source-and-license.md) and [roadmap](docs/roadmap.md).

## Companion project

[longevitywxz/aftercare-agent-harness](https://github.com/longevitywxz/aftercare-agent-harness) focuses on the other half of the workflow.

[Learning path / 学习顺序](docs/learning.md) · [Change history / 改进记录](CHANGELOG.md)
