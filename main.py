import asyncio
import json
import os
import queue
import threading
import traceback
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

load_dotenv()

from agents import build_crew  # noqa: E402
from emailer import send_brief  # noqa: E402


app = FastAPI(title="Competitor Research Agent")

FRONTEND_DIR = Path(__file__).parent / "frontend"


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


class RunRequest(BaseModel):
    urls: list[str]


def _send(q: queue.Queue, event: str, data) -> None:
    payload = data if isinstance(data, str) else json.dumps(data)
    q.put({"event": event, "data": payload})


def _run_pipeline(urls: list[str], q: queue.Queue) -> None:
    try:
        _send(q, "status", {"agent": "scraper", "state": "running",
                            "message": f"Scraping {len(urls)} URL(s)..."})
        _send(q, "log", "Building crew and initialising Gemini LLM...")

        crew, (scrape_task, analyse_task, report_task) = build_crew(urls)

        # CrewAI doesn't natively expose per-task streaming events in a stable
        # way across versions, so we poll task .output between phases by
        # running the crew in a worker thread and emitting status transitions
        # based on whether each task has produced output.

        result_holder: dict = {}

        def _kickoff():
            try:
                result_holder["result"] = crew.kickoff()
            except Exception as e:
                result_holder["error"] = e
                result_holder["tb"] = traceback.format_exc()

        worker = threading.Thread(target=_kickoff, daemon=True)
        worker.start()

        phase_order = [
            ("scraper", scrape_task, "Web Content Collector"),
            ("analyst", analyse_task, "Competitive Intelligence Analyst"),
            ("reporter", report_task, "Weekly Brief Writer"),
        ]
        announced_running = {"scraper"}
        completed: set = set()

        while worker.is_alive():
            for key, task, label in phase_order:
                if key in completed:
                    continue
                out = getattr(task, "output", None)
                if out is not None:
                    completed.add(key)
                    text = getattr(out, "raw", None) or str(out)
                    _send(q, "status", {"agent": key, "state": "done",
                                        "message": f"{label} finished."})
                    _send(q, "agent_output", {"agent": key, "text": text})

                    # announce the next agent as running
                    idx = [p[0] for p in phase_order].index(key)
                    if idx + 1 < len(phase_order):
                        next_key, _, next_label = phase_order[idx + 1]
                        if next_key not in announced_running:
                            announced_running.add(next_key)
                            _send(q, "status", {"agent": next_key, "state": "running",
                                                "message": f"{next_label} working..."})
            worker.join(timeout=0.5)

        # Final sweep after worker finishes
        for key, task, label in phase_order:
            if key in completed:
                continue
            out = getattr(task, "output", None)
            if out is not None:
                completed.add(key)
                text = getattr(out, "raw", None) or str(out)
                _send(q, "status", {"agent": key, "state": "done",
                                    "message": f"{label} finished."})
                _send(q, "agent_output", {"agent": key, "text": text})

        if "error" in result_holder:
            _send(q, "error", f"Pipeline failed: {result_holder['error']}")
            _send(q, "log", result_holder.get("tb", ""))
            _send(q, "done", {"ok": False})
            return

        final = result_holder.get("result")
        final_text = getattr(final, "raw", None) or str(final) if final else ""

        _send(q, "log", "Sending email...")
        ok, msg = send_brief(final_text)
        if ok:
            _send(q, "email", {"ok": True, "message": msg})
        else:
            _send(q, "email", {"ok": False, "message": msg})

        _send(q, "done", {"ok": True})

    except Exception as e:
        _send(q, "error", f"Unhandled error: {e}")
        _send(q, "log", traceback.format_exc())
        _send(q, "done", {"ok": False})


@app.post("/api/run")
async def run_analysis(req: RunRequest):
    # Kept as a non-streaming fallback; the UI uses /api/stream below.
    return {"accepted": True, "count": len(req.urls)}


@app.get("/api/stream")
async def stream(urls: str):
    """SSE endpoint. `urls` is a newline- or comma-separated string."""
    parts = [u.strip() for u in urls.replace(",", "\n").splitlines() if u.strip()]
    if not parts:
        async def empty():
            yield {"event": "error", "data": "No URLs provided."}
            yield {"event": "done", "data": json.dumps({"ok": False})}
        return EventSourceResponse(empty())

    q: queue.Queue = queue.Queue()
    threading.Thread(target=_run_pipeline, args=(parts, q), daemon=True).start()

    async def event_gen():
        loop = asyncio.get_event_loop()
        while True:
            item = await loop.run_in_executor(None, q.get)
            yield item
            if item.get("event") == "done":
                break

    return EventSourceResponse(event_gen())
