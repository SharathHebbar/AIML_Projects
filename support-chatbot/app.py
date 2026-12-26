import os
import requests
import streamlit as st

st.set_page_config(page_title="AI Support Assistant", page_icon="💬", layout="wide")

API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=os.environ.get("GROQ_API_KEY", ""),
        type="password",
    )
    groq_model = st.text_input("Groq Model ID", value="openai/gpt-oss-20b")

    st.divider()
    st.subheader("📚 Knowledge Base")
    uploaded_kb = st.file_uploader("Upload FAQ (.md / .txt)", type=["md", "txt"])
    if uploaded_kb and st.button("Ingest Document", use_container_width=True):
        try:
            resp = requests.post(
                f"{API_BASE}/ingest",
                files={"file": (uploaded_kb.name, uploaded_kb.getvalue(), "text/plain")},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            st.success(f"Added {data['chunks_added']} chunks (Total: {data['total_chunks']}).")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("📊 Live Support Metrics")
    try:
        s = requests.get(f"{API_BASE}/stats", timeout=5).json()
        c1, c2 = st.columns(2)
        c1.metric("Deflected", s["deflected"])
        c2.metric("Escalated", s["escalated"])
        st.caption(f"Avg Latency: **{s['avg_latency_ms']} ms** | KB Chunks: **{s['kb_chunks']}**")
    except Exception:
        st.warning("FastAPI backend offline. Start it with `uvicorn api:app`.")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Area ---
st.title("💬 AI Customer Support Chatbot")
st.caption("Grounded RAG over your FAQ knowledge base with automatic human escalation.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            meta = msg["meta"]
            st.caption(
                f"Intent: `{meta['intent']}` | Confidence: `{meta['confidence']:.2f}` | Latency: `{meta['latency_ms']} ms`"
            )
            if meta.get("escalate_to_human"):
                st.warning(f"🚨 Escalate to Human Agent — {meta['escalation_summary']}")

if prompt := st.chat_input("Ask about shipping, returns, billing, or support..."):
    if not groq_api_key:
        st.error("Enter your Groq API key in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/chat",
                    json={
                        "message": prompt,
                        "api_key": groq_api_key,
                        "model": groq_model,
                        "history": history,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()

                st.markdown(data["reply"])
                st.caption(
                    f"Intent: `{data['intent']}` | Confidence: `{data['confidence']:.2f}` | Latency: `{data['latency_ms']} ms`"
                )
                if data.get("escalate_to_human"):
                    st.warning(f"🚨 Escalate to Human Agent — {data['escalation_summary']}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["reply"],
                        "meta": data,
                    }
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")