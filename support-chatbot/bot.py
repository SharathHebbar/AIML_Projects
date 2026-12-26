import json
import time
from typing import List
from groq import Groq
from pydantic import BaseModel, Field


class SupportResponse(BaseModel):
    reply: str = Field(
        default="I'm not fully sure about that. Let me connect you with a human support agent.",
        description="Helpful, concise customer-facing answer grounded strictly in the provided context.",
    )
    intent: str = Field(
        default="general_inquiry",
        description="Short category tag (e.g., shipping, refunds, billing, technical, human_agent, out_of_scope).",
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="0.0 to 1.0 confidence that the answer is fully supported by the knowledge base.",
    )
    escalate_to_human: bool = Field(
        default=False,
        description="True if the user asks for a human, is frustrated, involves fraud/dispute, or confidence < 0.6.",
    )
    escalation_summary: str = Field(
        default="",
        description="1-line summary for the human support agent if escalate_to_human is True, else empty string.",
    )


SYSTEM_PROMPT = """You are a reliable, empathetic customer support assistant.
Answer ONLY using the provided Knowledge Base Context and conversation history.
Do NOT invent policies, prices, or timelines. If the answer isn't in the context, set confidence below 0.5 and set escalate_to_human to true.

You MUST return ONLY a valid JSON object matching these exact keys:
- "reply": string
- "intent": string
- "confidence": float (0.0 to 1.0)
- "escalate_to_human": boolean
- "escalation_summary": string
"""


def generate_support_reply(
    user_message: str,
    context_chunks: List[str],
    history: List[dict],
    api_key: str,
    model: str = "openai/gpt-oss-20b",
) -> tuple[SupportResponse, float]:
    """Generates a structured support response and returns (SupportResponse, latency_ms)."""
    if not api_key:
        raise ValueError("Missing Groq API key.")

    client = Groq(api_key=api_key)
    context_block = "\n\n---\n\n".join(context_chunks) if context_chunks else "No matching KB context found."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Keep last 6 turns for compact memory
    for turn in history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append(
        {
            "role": "user",
            "content": f"Knowledge Base Context:\n{context_block}\n\nCustomer Message: {user_message}",
        }
    )

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=messages,
        temperature=0.1,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_json = resp.choices[0].message.content
    parsed = SupportResponse.model_validate_json(raw_json)

    # Hard deterministic guardrail: always escalate if confidence < 0.6
    if parsed.confidence < 0.6 and not parsed.escalate_to_human:
        parsed.escalate_to_human = True
        if not parsed.escalation_summary:
            parsed.escalation_summary = f"Low confidence ({parsed.confidence:.2f}) on: {user_message[:120]}"

    return parsed, latency_ms