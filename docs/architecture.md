# 保险条款检索与核验架构

[流程图](assets/cover.svg)

用户提出条款问题，系统只在绑定的产品版本内查原文；顾问选择依据，核验角色检查候选，服务端最后校验引用。它解释规则，不查询现实保单进度，也不执行赔付。

```mermaid
flowchart LR
  UI[独立网页] --> API[FastAPI 账号与会话]
  API --> G[LangGraph 顾问与核验]
  G --> T[只读目录与条款工具]
  T --> R[子块 BM25 与向量召回]
  R --> P[校验同版本父章节并重排]
  P --> G
  G --> V[原文与覆盖校验]
  V --> UI
  G <--> C[持久 Checkpointer]
```

## 核心模块

| 你想理解的事 | 文件 | 作用 |
| --- | --- | --- |
| HTTP 怎么接入 | `app/web.py` | 装配路由、异常响应、启动数据库 |
| 一次咨询怎么处理 | `app/business/insurance.py` | 缺项追问、产品版本、结果状态、证据校验 |
| 模型怎么用工具 | `app/business/insurance_agent.py` | 工具 schema、调用上限、身份与版本绑定、顾问/核验交接 |
| 业务与 Agent 如何连接 | `app/business/insurance_agent_bridge.py` | 把当前用户及产品版本绑定到工具，不接受模型修改权限 |
| 资料怎么进入检索 | `insurance_pdf.py`、`app/services/pdf_pipeline.py` | 文本 PDF 解析、页面父块、500 字子块与 50 字重叠；不包含 OCR |
| 为什么不只查子块 | `insurance_parent_child.py`、`insurance_retrieval.py` | 子块召回后回取同源父章节，保存跨句条件与材料上下文 |
| 怎么调模型 | `app/services/providers.py` | Qwen 兼容 API、Embedding、重排、每次请求审计 |
| 怎么恢复 | `insurance_checkpoint.py`、`insurance_chat.py` | SQLite/PostgreSQL 检查点、请求摘要、会话修订号、不确定调用不自动重发 |
| 怎么展示进度 | `insurance_stream.py` | SSE 推送处理事件，答案校验后再作为结果发送 |
| 怎么查看执行摘要 | `observability.py` | 按账号读取会话状态、模型/工具次数和证据数量，不返回原始提示词 |

以上未写完整路径的业务文件都在 `app/business/`。

## 方案取舍

- LangGraph 负责有状态循环、工具交接和检查点；LangChain 生态用于文本与检索组件。公开 PDF 适配独立实现，不依赖课程包。
- 子块便于命中短问题，父块补全前提；父块过大会增加 Token，需要上下文预算和重排。
- 版本过滤和原文匹配由服务端强制执行。模型核验角色只能提出修改或转人工，不能绕过校验。
- 默认本地 JSON 索引与 SQLite 便于运行。Milvus、PostgreSQL 是可配置适配器，默认启动不代表已验收这些外部服务。
- 当前公开目录只有构造教学产品，不提供课程商品推荐服务或真实报价。上传 PDF 须由使用者拥有使用权限。

## API 和页面的范围

网页覆盖建号、导入教学资料、按版本咨询和执行摘要。PDF 导入、SSE、续接、材料核实等可在 `/docs` 查看 API；没有把所有 API 都放成页面按钮。
前端是独立 HTML/CSS/JavaScript，服务端不把密钥传给页面。开发代理会缓冲流，SSE 应直连 API 或使用提供的 Nginx 配置。
