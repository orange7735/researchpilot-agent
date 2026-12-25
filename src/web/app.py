import asyncio
from datetime import datetime
import json
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn
from src.config import get_settings
from src.pipeline import ResearchPilotPipeline
from src.tools.pdf_exporter import export_markdown_to_pdf

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=2)
    max_questions: int = Field(4, ge=1, le=6)
    enable_critic: bool = True


def _format_sse(event_name: str, data: Any) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    *,
    pipeline: ResearchPilotPipeline | None = None,
    output_dir: Path | None = None,
) -> FastAPI:
    settings = get_settings()
    target_out = (output_dir or settings.output_dir).resolve()
    target_out.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="ResearchPilot Web Console", version="0.4.0")
    app.state.pipeline = pipeline

    def _get_pipeline(enable_critic: bool) -> ResearchPilotPipeline:
        if app.state.pipeline is not None:
            return app.state.pipeline
        if not settings.deepseek_api_key or settings.deepseek_api_key == "your_deepseek_api_key_here":
            raise HTTPException(status_code=500, detail="未配置有效的 DEEPSEEK_API_KEY，请检查 .env 文件。")
        return ResearchPilotPipeline(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model=settings.deepseek_model,
            tavily_api_key=settings.tavily_api_key,
            max_concurrency=settings.max_concurrent_researchers,
            enable_web_search=True,
            enable_critic=enable_critic,
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/reports")
    def list_reports() -> dict[str, Any]:
        files: list[dict[str, Any]] = []
        for p in sorted(target_out.glob("report_*.md"), reverse=True)[:20]:
            pdf_sibling = p.with_suffix(".pdf")
            files.append({
                "md_filename": p.name,
                "pdf_filename": pdf_sibling.name if pdf_sibling.exists() else None,
                "size_bytes": p.stat().st_size,
            })
        return {"reports": files}

    @app.get("/api/reports/{filename}")
    def download_report(filename: str) -> FileResponse:
        if Path(filename).name != filename or Path(filename).suffix.lower() not in {".md", ".pdf"}:
            raise HTTPException(status_code=400, detail="非法文件名。")
        target_file = (target_out / filename).resolve()
        if target_file.parent != target_out or not target_file.exists():
            raise HTTPException(status_code=404, detail="报告文件不存在。")
        media_type = "application/pdf" if target_file.suffix.lower() == ".pdf" else "text/markdown; charset=utf-8"
        return FileResponse(target_file, media_type=media_type, filename=filename)

    @app.post("/api/research/stream")
    async def research_stream(req: ResearchRequest) -> StreamingResponse:
        active_pipeline = _get_pipeline(req.enable_critic)

        async def event_generator():
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def on_event(ev: str, data: dict[str, Any]) -> None:
                await queue.put((ev, data))

            async def _runner() -> None:
                try:
                    res = await active_pipeline.run(
                        req.topic,
                        max_questions=req.max_questions,
                        on_event=on_event,
                    )
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    md_name = f"report_{stamp}.md"
                    md_path = target_out / md_name
                    md_path.write_text(res.report_markdown + "\n", encoding="utf-8")

                    pdf_path = export_markdown_to_pdf(
                        res.report_markdown,
                        target_out / f"report_{stamp}.pdf",
                        title=res.plan.topic,
                    )
                    speedup = round(res.research_sum_ms / max(1, res.research_wall_ms), 2)
                    await queue.put((
                        "done",
                        {
                            "topic": res.plan.topic,
                            "objective": res.plan.objective,
                            "report_markdown": res.report_markdown,
                            "md_filename": md_name,
                            "pdf_filename": pdf_path.name if pdf_path else None,
                            "metrics": {
                                "research_wall_ms": res.research_wall_ms,
                                "research_sum_ms": res.research_sum_ms,
                                "speedup": speedup,
                                "total_elapsed_ms": res.total_elapsed_ms,
                                "total_tokens": res.total_tokens,
                                "verified_urls": len(res.citation_audit.verified_urls),
                                "removed_fake_urls": len(res.citation_audit.removed_fake_urls),
                                "revision_rounds": res.revision_rounds,
                                "critic_scores": [r.score for r in res.critic_reviews],
                            },
                        },
                    ))
                except Exception as exc:
                    await queue.put(("error", {"message": str(exc)}))
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_runner())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    ev_name, payload = item
                    yield _format_sse(ev_name, payload)
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run("src.web.app:app", host="127.0.0.1", port=8001, reload=False)
