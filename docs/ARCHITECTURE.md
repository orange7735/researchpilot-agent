# ResearchPilot 系统架构与模块说明

本文档说明 ResearchPilot（Multi-Agent 深度调研与自动研报助手）的多智能体角色分工、异步并发机制、联网去噪管线与防幻觉校验设计。

---

## 1. 多智能体流水线图

```mermaid
flowchart TD
    User["用户课题输入 (Web UI / CLI)"] --> Planner["Planner Agent (JSON 结构化拆题)"]
    Planner -->|Q1..Qn| Pool["asyncio.gather + Semaphore 并发调度"]
    Pool --> R1["Researcher-1 (多源搜索 + HTML 清洗)"]
    Pool --> R2["Researcher-2 (多源搜索 + HTML 清洗)"]
    Pool --> Rn["Researcher-N (多源搜索 + HTML 清洗)"]
    R1 & R2 & Rn --> Writer["Writer Agent (综合撰写 + URL 核验)"]
    Writer --> Critic{"Critic Agent (评分与缺口审查)"}
    Critic -->|passed=false 且轮次 < 上限| Pool
    Critic -->|passed=true 或达到上限| Export["导出 Markdown & A4 PDF"]
```

---

## 2. 核心设计要点

1. **结构化拆题与异步并发限流**
   - [src/agents/planner.py](../src/agents/planner.py)：通过 `response_format={"type": "json_object"}` 与 Pydantic `ResearchPlan` 强校验，将复杂课题拆分为 3~5 个独立子问题及搜索词。
   - [src/agents/researcher.py](../src/agents/researcher.py)：使用 `AsyncOpenAI` + `asyncio.gather` 并行推进全部子问题，配合 `asyncio.Semaphore(max_concurrency)` 控制同时在途请求数，避免接口限流。
2. **多源并发检索与正文去噪**
   - [src/tools/web_search.py](../src/tools/web_search.py)：内置国内直连稳定的三路公开数据源（GitHub Repositories API、Hacker News Algolia API、arXiv Atom API），并支持可选接入 Tavily 通用搜索；对返回结果按 URL 去重。
   - [src/tools/web_fetcher.py](../src/tools/web_fetcher.py)：并发抓取网页 HTML，先用 `BeautifulSoup` 清理 `<script>/<style>/<nav>/<footer>/<aside>`，再用 `trafilatura` 提取正文并截断长度，降低无效噪声对模型上下文的干扰。
3. **URL 引用真实性核验（防假链接幻觉）**
   - [src/agents/citation_verifier.py](../src/agents/citation_verifier.py)：维护本次调研实际检索/抓取过的 `allowed_urls` 白名单，扫描生成报告中的所有 URL，保留真实链接并拦截替换为 `[未核验链接已移除]`，文末统一追加已核验参考清单。
4. **Critic 反思打回与断点防死循环**
   - [src/agents/critic.py](../src/agents/critic.py) & [src/pipeline.py](../src/pipeline.py)：对照 `ResearchPlan` 检查报告覆盖率并打分（1~10 分）；若 `passed=false` 则产出最多 2 个 `followup_queries` 派发给 Researcher 补查再由 Writer 修订，同时通过 `max_revisions=2` 防止无限往复。
5. **SSE 实时看板与一键导出**
   - [src/web/app.py](../src/web/app.py) & [src/tools/pdf_exporter.py](../src/tools/pdf_exporter.py)：通过 `asyncio.Queue` 将流水线各阶段事件实时推送到浏览器，并在结束后导出 `.md` 与 A4 `.pdf` 报告至 `output/`。
