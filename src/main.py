import asyncio
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from src.config import get_settings
from src.pipeline import ResearchPilotPipeline
from src.tools.pdf_exporter import export_markdown_to_pdf


async def run_cli() -> None:
    console = Console()
    settings = get_settings()

    if not settings.deepseek_api_key or settings.deepseek_api_key == "your_deepseek_api_key_here":
        console.print(
            Panel(
                "未检测到有效的 DEEPSEEK_API_KEY。\n"
                "在 d:\\智能体项目\\Project_2 目录下复制 Project_1 的配置或编辑 .env：\n"
                "Copy-Item ..\\Project_1\\.env .env",
                title="ResearchPilot 配置提示",
                border_style="yellow",
            )
        )
        return

    console.print(
        Panel(
            f"模型: {settings.deepseek_model} | 最大并发研究员数: {settings.max_concurrent_researchers} | 审稿打回上限: 2 轮\n"
            "输入你想深度调研的主题（例如：'LangGraph vs CrewAI vs AutoGen multi-agent framework'）\n"
            "输入 'exit' 退出。",
            title="ResearchPilot Phase 3 (Multi-Agent + 联网核验 + Critic 反思)",
            border_style="blue",
        )
    )

    pipeline = ResearchPilotPipeline(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_model,
        tavily_api_key=settings.tavily_api_key,
        max_concurrency=settings.max_concurrent_researchers,
        enable_web_search=True,
        enable_critic=True,
    )

    while True:
        try:
            topic = console.input("\n[bold yellow]调研主题>[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not topic:
            continue
        if topic.lower() in {"exit", "quit", "q"}:
            break

        console.print("[cyan]正在执行：Planner 拆题 -> 并发联网调研 -> Writer 撰写 -> Critic 审稿核查...[/cyan]")
        result = await pipeline.run(topic)

        table = Table(title=f"调研拆解与补查记录: {result.plan.objective}")
        table.add_column("ID", style="cyan", width=6)
        table.add_column("子问题")
        table.add_column("检索来源数", justify="right", width=10)
        table.add_column("单路耗时", justify="right", width=10)
        for f in result.findings:
            table.add_row(f.question_id, f.question, str(len(f.sources)), f"{f.elapsed_ms}ms")
        console.print(table)

        console.print(Panel(result.report_markdown, title="ResearchPilot 终稿报告", border_style="green"))

        settings.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_md = settings.output_dir / f"report_{stamp}.md"
        out_md.write_text(result.report_markdown + "\n", encoding="utf-8")
        out_pdf = export_markdown_to_pdf(
            result.report_markdown,
            settings.output_dir / f"report_{stamp}.pdf",
            title=result.plan.topic,
        )

        critic_summary = "未启用"
        if result.critic_reviews:
            scores = " -> ".join(f"{r.score}/10" for r in result.critic_reviews)
            critic_summary = f"评分 {scores} (打回重写 {result.revision_rounds} 轮)"

        speedup = round(result.research_sum_ms / max(1, result.research_wall_ms), 2)
        console.print(
            f"[dim]并发耗时={result.research_wall_ms}ms vs 累计串行估算={result.research_sum_ms}ms (提速 {speedup}x) | "
            f"Critic: {critic_summary} | 已核验引用={len(result.citation_audit.verified_urls)} | "
            f"total_tokens={result.total_tokens}[/dim]"
        )
        console.print(f"[dim]已导出 Markdown: {out_md}" + (f" | PDF: {out_pdf}[/dim]" if out_pdf else "[/dim]"))


def main() -> None:
    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
