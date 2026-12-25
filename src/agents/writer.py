from typing import Any
from src.agents.citation_verifier import CitationAudit, verify_report_citations
from src.agents.planner import ResearchPlan
from src.agents.researcher import ResearchFinding

WRITER_SYSTEM_PROMPT = """你是一名专业的技术研报主笔（Writer Agent）。
请基于规划目标和各研究员提交的子问题调研结果，撰写一份结构清晰、可落地阅读的 Markdown 调研报告：
1. 包含：执行摘要、核心对比/分析（可用 Markdown 表格）、各维度分项结论、选型建议与待核实风险；
2. 引用事实数据时，请直接使用材料中给出的真实 URL，严禁虚构任何未出现在材料中的网址；
3. 表述精炼准确，减少空洞套话。"""


class WriterAgent:
    """Synthesizes parallel research findings, supports Critic revisions, and verifies URLs."""

    def __init__(self, client: Any, model: str = "deepseek-chat") -> None:
        self.client = client
        self.model = model

    async def write_report(
        self,
        plan: ResearchPlan,
        findings: list[ResearchFinding],
        *,
        previous_draft: str = "",
        revision_feedback: str = "",
    ) -> tuple[str, CitationAudit, int]:
        sections: list[str] = []
        allowed_urls: set[str] = set()
        sources_catalog: list[tuple[str, str]] = []

        for f in findings:
            src_lines = []
            for s in f.sources:
                allowed_urls.add(s.url)
                sources_catalog.append((s.title, s.url))
                src_lines.append(f"- {s.title}: {s.url}")
            src_block = "\n".join(src_lines) if src_lines else "（无外部 URL）"
            sections.append(
                f"### [{f.question_id}] {f.question}\n{f.summary}\n\n可用真实来源：\n{src_block}"
            )

        combined_notes = "\n\n".join(sections)
        if revision_feedback:
            user_prompt = (
                f"调研主题：{plan.topic}\n"
                f"调研目标：{plan.objective}\n\n"
                f"【审稿人打回修改意见】\n{revision_feedback}\n\n"
                f"【上一版初稿（节选）】\n{previous_draft[:2500]}\n\n"
                f"【全部调研笔记（含最新补查结果）】\n{combined_notes}\n\n"
                "请结合审稿意见与最新补查材料，重新输出完整修订版调研报告（Markdown 格式）。"
            )
        else:
            user_prompt = (
                f"调研主题：{plan.topic}\n"
                f"调研目标：{plan.objective}\n\n"
                f"以下是各研究员并发收集的调研笔记：\n\n{combined_notes}\n\n"
                "请整合撰写最终调研报告（Markdown 格式）。"
            )

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": WRITER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        usage = getattr(response, "usage", None)
        tokens = int(usage.total_tokens) if usage and getattr(usage, "total_tokens", None) else 0
        raw_report = (response.choices[0].message.content or "").strip()
        audit = verify_report_citations(raw_report, allowed_urls, sources_catalog)
        return audit.cleaned_markdown, audit, tokens
