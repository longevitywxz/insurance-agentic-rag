from __future__ import annotations

import time

from app.models.schemas import AgentResponse, TraceItem
from app.services.rag_engine import RagEngine


class AgentEngine:
    """Deterministic tool router that mirrors an Agentic RAG workflow."""

    def __init__(self, rag_engine: RagEngine) -> None:
        self.rag_engine = rag_engine

    def run(self, kb_id: int, user_input: str, tools: list[str]) -> AgentResponse:
        selected_tools = tools or self._select_tools(user_input)
        trace: list[TraceItem] = []
        outputs: list[str] = []

        for step, tool in enumerate(selected_tools, start=1):
            started = time.perf_counter()
            try:
                if tool == "knowledge_search":
                    answer, references, _ = self.rag_engine.answer(kb_id, user_input, "hybrid", 12, 5)
                    outputs.append(answer)
                    output = f"Hit {len(references)} relevant chunks"
                    trace.append(self._trace(step, tool, user_input, output, started, "success", "Knowledge search completed"))
                elif tool == "document_summary":
                    output = self.rag_engine.summarize_document(kb_id)
                    outputs.append(output)
                    trace.append(self._trace(step, tool, user_input, output[:240], started, "success", "Document summary completed"))
                elif tool == "jd_analyzer":
                    output = self._analyze_jd(user_input)
                    outputs.append(output)
                    trace.append(self._trace(step, tool, user_input, output, started, "success", "JD analysis completed"))
                elif tool == "resume_analyzer":
                    output = self._analyze_resume(user_input)
                    outputs.append(output)
                    trace.append(self._trace(step, tool, user_input, output, started, "success", "Resume analysis completed"))
                elif tool == "career_match":
                    output = self._career_match(user_input)
                    outputs.append(output)
                    trace.append(self._trace(step, tool, user_input, output, started, "success", "Career matching completed"))
                else:
                    trace.append(self._trace(step, tool, user_input, "", started, "skipped", "Tool is not registered"))
            except Exception as exc:
                trace.append(self._trace(step, tool, user_input, "", started, "failed", "Tool execution failed", str(exc)))

        return AgentResponse(answer="\n\n".join(outputs) if outputs else "No executable tool was selected.", trace=trace)

    def _select_tools(self, user_input: str) -> list[str]:
        lowered = user_input.lower()
        tools = ["knowledge_search"]
        if "summary" in lowered or "summarize" in lowered:
            tools.append("document_summary")
        if "jd" in lowered or "job" in lowered:
            tools.append("jd_analyzer")
        if "resume" in lowered:
            tools.append("resume_analyzer")
        if "jd" in lowered and ("resume" in lowered or "简历" in user_input):
            tools.append("career_match")
        return tools

    def _analyze_jd(self, text: str) -> str:
        keywords = self._matched_keywords(text)
        return (
            "【JD 解析】\n"
            f"1. 核心技术栈：{', '.join(keywords[:10]) if keywords else '需要结合岗位原文进一步抽取'}。\n"
            "2. 岗位画像：AI 后端岗位通常同时考察 Java 工程能力、Python AI 服务能力、RAG 检索链路、部署运维和可观测性。\n"
            "3. 加分信号：能讲清混合检索、Rerank、低置信拒答、评估指标、Agent Trace 和线上稳定性设计。\n"
            "4. 简历映射方式：每个技术点都要落到项目证据，例如接口、状态机、检索分数、Dashboard 指标或压测结果。"
        )

    def _analyze_resume(self, text: str) -> str:
        keywords = self._matched_keywords(text)
        return (
            "【简历诊断】\n"
            f"1. 已体现关键词：{', '.join(keywords[:10]) if keywords else '当前输入中技术关键词不足'}。\n"
            "2. 需要增强：不要只写“实现 RAG”，要写清数据规模、检索链路、引用准确率、拒答策略、P95 延迟和评估结果。\n"
            "3. 推荐表达：使用“负责设计/实现/优化 + 技术方案 + 指标结果 + 业务价值”的结构。\n"
            "4. 风险提示：如果只堆 LangChain、Qdrant、Redis 等名词，面试追问时容易暴露没有完整工程闭环。"
        )

    def _career_match(self, text: str) -> str:
        jd_section = self._between(text, "【目标 JD】", "【我的简历】")
        resume_section = self._between(text, "【我的简历】", "【项目描述】")
        project_section = text.split("【项目描述】", 1)[-1] if "【项目描述】" in text else text
        jd_keywords = set(self._matched_keywords(jd_section))
        evidence_keywords = set(self._matched_keywords(resume_section + "\n" + project_section))
        matched = sorted(jd_keywords & evidence_keywords)
        missing = sorted(jd_keywords - evidence_keywords)
        score = int(100 * len(matched) / max(len(jd_keywords), 1)) if jd_keywords else 60
        if score < 45:
            level = "风险较高，需要补项目证据"
        elif score < 75:
            level = "基本匹配，但需要强化表达"
        else:
            level = "匹配度较高，可进入面试包装"
        return (
            "【岗位匹配结论】\n"
            f"匹配评分：{score}/100，判断：{level}。\n"
            f"已匹配能力：{', '.join(matched) if matched else '暂未识别出强匹配证据'}。\n"
            f"待补能力：{', '.join(missing) if missing else '暂无明显缺口'}。\n\n"
            "【简历改写建议】\n"
            "1. 项目标题建议改成“企业级 RAG 知识库与 AgentOps 平台”，突出垂直问题和工程闭环。\n"
            "2. 项目描述要写“文档入库状态机、混合检索、Rerank、引用溯源、低置信拒答、Prompt 预览、Feedback、Dashboard”。\n"
            "3. 每条经历补一个结果指标：如查询延迟、命中率、Chunk 数、评估集规模、可演示数据集。\n\n"
            "【面试追问准备】\n"
            "1. 为什么向量检索还要加 BM25？\n"
            "2. Rerank 放在什么阶段，为什么只处理 Top N？\n"
            "3. 如何判断应该拒答，而不是让模型硬答？\n"
            "4. 如果上传复杂 PDF，如何处理表格、页码和引用溯源？"
        )

    def _matched_keywords(self, text: str) -> list[str]:
        specs = [
            ("Java", ["java"]),
            ("Spring Boot", ["spring boot", "springboot"]),
            ("Spring Security", ["spring security"]),
            ("MySQL", ["mysql"]),
            ("Redis", ["redis"]),
            ("消息队列", ["mq", "rabbitmq", "kafka", "消息队列"]),
            ("Docker", ["docker"]),
            ("FastAPI", ["fastapi"]),
            ("Python", ["python"]),
            ("Embedding", ["embedding", "向量化"]),
            ("向量检索", ["向量检索", "vector"]),
            ("BM25", ["bm25"]),
            ("Rerank", ["rerank", "重排"]),
            ("RAG", ["rag"]),
            ("Agent", ["agent", "tool calling", "工具调用"]),
            ("可观测性", ["dashboard", "trace", "日志", "可观测"]),
            ("评估指标", ["recall", "mrr", "hit rate", "p95", "评估"]),
            ("引用溯源", ["引用", "溯源", "citation"]),
            ("低置信拒答", ["拒答", "置信", "幻觉"]),
        ]
        lowered = text.lower()
        result = []
        for label, aliases in specs:
            if any(alias in lowered for alias in aliases):
                result.append(label)
        return result

    def _between(self, text: str, start: str, end: str) -> str:
        if start not in text:
            return ""
        value = text.split(start, 1)[1]
        if end in value:
            return value.split(end, 1)[0]
        return value

    def _trace(self, step: int, tool: str, input_text: str, output: str, started: float, status: str,
               message: str, error: str | None = None) -> TraceItem:
        return TraceItem(
            step=step,
            tool=tool,
            status=status,
            message=message,
            input=input_text,
            output=output,
            latencyMs=int((time.perf_counter() - started) * 1000),
            errorMessage=error,
        )
