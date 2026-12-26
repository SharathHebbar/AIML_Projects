from collections import Counter
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from bot import SupportResponse, generate_support_reply
from kb import LocalKnowledgeBase

app = FastAPI(title="AI Customer Support API", version="1.0.0")

kb = LocalKnowledgeBase()
STARTER_FAQ = Path("sample_faq.md")
if STARTER_FAQ.exists():
    kb.ingest_file(STARTER_FAQ)

# Lightweight in-memory telemetry for the MVP dashboard
telemetry = {
    "total_queries": 0,
    "deflected": 0,
    "escalated": 0,
    "latencies_ms": [],
    "intents": Counter(),
}


class ChatRequest(BaseModel):
    message: str
    api_key: str
    model: str = "openai/gpt-oss-20b"
    history: List[dict] = []


class ChatResponse(SupportResponse):
    latency_ms: float
    matched_sources: List[str]


@app.get("/health")
def health():
    return {"status": "ok", "kb_chunks": len(kb.chunks)}


@app.get("/stats")
def stats():
    avg_latency = (
        sum(telemetry["latencies_ms"]) / len(telemetry["latencies_ms"])
        if telemetry["latencies_ms"]
        else 0.0
    )
    return {
        "total_queries": telemetry["total_queries"],
        "deflected": telemetry["deflected"],
        "escalated": telemetry["escalated"],
        "avg_latency_ms": round(avg_latency, 1),
        "top_intents": dict(telemetry["intents"].most_common(5)),
        "kb_chunks": len(kb.chunks),
    }


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Only UTF-8 .txt or .md files are supported.")
    added = kb.ingest_text(text)
    return {"filename": file.filename, "chunks_added": added, "total_chunks": len(kb.chunks)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    matches = kb.search(req.message, top_k=3)
    context_chunks = [chunk for chunk, score in matches if score >= 0.2]

    try:
        result, latency_ms = generate_support_reply(
            user_message=req.message,
            context_chunks=context_chunks,
            history=req.history,
            api_key=req.api_key,
            model=req.model,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    telemetry["total_queries"] += 1
    telemetry["latencies_ms"].append(latency_ms)
    telemetry["intents"][result.intent] += 1
    if result.escalate_to_human:
        telemetry["escalated"] += 1
    else:
        telemetry["deflected"] += 1

    return ChatResponse(
        **result.model_dump(),
        latency_ms=round(latency_ms, 1),
        matched_sources=context_chunks,
    )