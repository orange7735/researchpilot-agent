import asyncio
from pathlib import Path
from fastapi.testclient import TestClient
from eval.eval_research_pilot import BenchmarkMockClient, _mock_fetch, _mock_search, run_benchmark_async
from src.pipeline import ResearchPilotPipeline
from src.web.app import create_app


def test_web_sse_stream_reports_and_download(tmp_path: Path) -> None:
    mock_client = BenchmarkMockClient(per_call_delay=0.01)
    pipeline = ResearchPilotPipeline(
        client=mock_client,
        max_concurrency=4,
        max_revisions=1,
        enable_web_search=True,
        enable_critic=True,
        search_fn=_mock_search,
        fetch_fn=_mock_fetch,
    )
    app = create_app(pipeline=pipeline, output_dir=tmp_path)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "ResearchPilot" in home.text

    stream_resp = client.post(
        "/api/research/stream",
        json={"topic": "LangGraph vs CrewAI", "max_questions": 4, "enable_critic": True},
    )
    assert stream_resp.status_code == 200
    text = stream_resp.text
    assert "event: planner_done" in text
    assert "event: researcher_done" in text
    assert "event: critic_done" in text
    assert "event: done" in text

    reports_resp = client.get("/api/reports")
    assert reports_resp.status_code == 200
    reports = reports_resp.json()["reports"]
    assert len(reports) == 1
    md_name = reports[0]["md_filename"]

    dl_md = client.get(f"/api/reports/{md_name}")
    assert dl_md.status_code == 200
    assert "修订终稿报告" in dl_md.text

    if reports[0]["pdf_filename"]:
        dl_pdf = client.get(f"/api/reports/{reports[0]['pdf_filename']}")
        assert dl_pdf.status_code == 200
        assert dl_pdf.content.startswith(b"%PDF-")

    # Guard against unsafe path traversal or invalid extensions
    bad_ext = client.get("/api/reports/secret.env")
    assert bad_ext.status_code == 400


def test_eval_research_pilot_benchmark(tmp_path: Path) -> None:
    report_path = tmp_path / "EVAL_REPORT.md"
    res = asyncio.run(run_benchmark_async(report_path=report_path))
    assert report_path.exists()
    conc = {r["max_concurrency"]: r for r in res["concurrency"]}
    assert conc[4]["speedup"] > conc[1]["speedup"]
    abl = {r["mode"]: r for r in res["ablation"]}
    assert abl["with_critic_reflection"]["quality_score"] > abl["without_critic"]["quality_score"]
