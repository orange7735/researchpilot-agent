import asyncio
import json
from typing import Any
import httpx
from src.agents.citation_verifier import verify_report_citations
from src.pipeline import ResearchPilotPipeline
from src.tools.web_fetcher import FetchedPage, extract_clean_text
from src.tools.web_search import SearchResult, search_multi_source
from tests.test_phase1_pipeline import FakeAsyncClient, FakeChoice, FakeCompletion, FakeMessage, FakeUsage


def test_extract_clean_text_strips_boilerplate() -> None:
    html = """
    <html>
      <head><title>LangGraph Guide</title><script>var secret = 1;</script><style>.ad{}</style></head>
      <body>
        <nav>首页 | 登录 | 注册 | 广告位招租</nav>
        <main>
          <h1>LangGraph 状态机编排实践</h1>
          <p>LangGraph 支持通过 StateGraph 和 Checkpointer 实现长周期智能体的断点保存与人工审批恢复。</p>
          <p>相比单纯的线性循环，状态图更适合复杂的反思打回与多智能体路由。</p>
        </main>
        <footer>Copyright 2026 版权所有</footer>
      </body>
    </html>
    """
    title, clean = extract_clean_text(html, max_chars=1000)
    assert "LangGraph Guide" in title
    assert "StateGraph" in clean
    assert "var secret" not in clean
    assert "广告位招租" not in clean


def test_search_multi_source_aggregates_and_deduplicates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.github.com" in url:
            return httpx.Response(200, json={
                "items": [
                    {"full_name": "langchain-ai/langgraph", "html_url": "https://github.com/langchain-ai/langgraph", "stargazers_count": 9000, "description": "Stateful agent framework"},
                ]
            })
        if "hn.algolia.com" in url:
            return httpx.Response(200, json={
                "hits": [
                    {"title": "Building Multi-Agent Systems", "url": "https://github.com/langchain-ai/langgraph", "points": 200, "num_comments": 45},
                    {"title": "Hybrid RAG Evaluation", "url": "https://example.org/hybrid-rag", "points": 120, "num_comments": 18},
                ]
            })
        if "export.arxiv.org" in url:
            atom = """<?xml version="1.0" encoding="UTF-8"?>
            <feed xmlns="http://www.w3.org/2005/Atom">
              <entry>
                <id>http://arxiv.org/abs/2501.00001</id>
                <title>Multi-Agent Reflection Survey</title>
                <summary>We study multi-agent planning and verification.</summary>
              </entry>
            </feed>"""
            return httpx.Response(200, text=atom)
        return httpx.Response(404)

    async def _run() -> list[SearchResult]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await search_multi_source("langgraph", client=client)

    results = asyncio.run(_run())
    urls = [r.url for r in results]
    assert len(urls) == len(set(urls))  # Deduplicated
    assert "https://github.com/langchain-ai/langgraph" in urls
    assert "https://example.org/hybrid-rag" in urls
    assert "http://arxiv.org/abs/2501.00001" in urls


def test_citation_verifier_removes_hallucinated_urls() -> None:
    raw = (
        "依据研究，LangGraph 表现优异（[官方仓库](https://github.com/langchain-ai/langgraph)），"
        "但不要相信编造来源（https://fake-hallucinated.example/2026）。"
    )
    allowed = {"https://github.com/langchain-ai/langgraph"}
    catalog = [("langchain-ai/langgraph", "https://github.com/langchain-ai/langgraph")]

    audit = verify_report_citations(raw, allowed, catalog)
    assert audit.verified_urls == ["https://github.com/langchain-ai/langgraph"]
    assert audit.removed_fake_urls == ["https://fake-hallucinated.example/2026"]
    assert "https://fake-hallucinated.example/2026" not in audit.cleaned_markdown
    assert "[未核验链接已移除]" in audit.cleaned_markdown
    assert "参考来源（已核验真实链接）" in audit.cleaned_markdown


class FakeWriterHallucinatingClient(FakeAsyncClient):
    def __init__(self) -> None:
        super().__init__(delay_sec=0.0)
        self.chat.completions = _HallucinatingCompletions()


class _HallucinatingCompletions:
    async def create(self, **kwargs: Any) -> FakeCompletion:
        messages = kwargs.get("messages", [])
        sys_prompt = messages[0]["content"] if messages else ""
        if "调研规划师" in sys_prompt:
            payload = {
                "topic": "Agent 编排",
                "objective": "评估编排能力",
                "sub_questions": [
                    {"id": "Q1", "question": "LangGraph 能力", "search_query": "langgraph", "focus": "workflow"}
                ],
            }
            return FakeCompletion([FakeChoice(FakeMessage(json.dumps(payload)))], FakeUsage(50))
        if "技术研报主笔" in sys_prompt:
            report = (
                "# 报告\n"
                "- 真实项目见 https://github.com/langchain-ai/langgraph\n"
                "- 虚构链接见 https://hallucinated.invalid/fake\n"
            )
            return FakeCompletion([FakeChoice(FakeMessage(report))], FakeUsage(80))
        return FakeCompletion([FakeChoice(FakeMessage("- 基于抓取正文得出要点"))], FakeUsage(40))


def test_phase2_pipeline_with_web_grounding_and_verification() -> None:
    async def mock_search(query: str) -> list[SearchResult]:
        return [SearchResult("LangGraph Repo", "https://github.com/langchain-ai/langgraph", "snippet", "github")]

    async def mock_fetch(urls: list[str]) -> dict[str, FetchedPage]:
        return {
            u: FetchedPage(url=u, title="LangGraph Repo", clean_text="清洗后的网页正文：支持有向图与人工审批。", fetch_ok=True)
            for u in urls
        }

    pipeline = ResearchPilotPipeline(
        client=FakeWriterHallucinatingClient(),
        enable_web_search=True,
        enable_critic=False,
        search_fn=mock_search,
        fetch_fn=mock_fetch,
    )
    res = asyncio.run(pipeline.run("Agent 编排"))
    assert len(res.findings[0].sources) == 1
    assert "清洗后的网页正文" in res.findings[0].sources[0].snippet
    assert res.citation_audit.verified_urls == ["https://github.com/langchain-ai/langgraph"]
    assert res.citation_audit.removed_fake_urls == ["https://hallucinated.invalid/fake"]
