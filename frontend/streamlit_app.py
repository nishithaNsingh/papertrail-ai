import os
import html
import requests
import streamlit as st

API_BASE_URL = os.getenv("PAPERTRAIL_API_URL", "http://localhost:8000")

st.set_page_config(page_title="PaperTrail AI", page_icon="📚", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
.stApp {background:#0b1020;color:#edf2fb;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"] {background:#0e1728;border-right:1px solid #26334a}
h1,h2,h3 {font-family:'Manrope',sans-serif;color:#edf2fb}
.block {background:#141f33;border:1px solid #293750;border-radius:15px;padding:16px;margin:10px 0}
.muted {color:#9aa9c0;font-size:12px}
.user {background:#202748;border:1px solid #3b477a;border-radius:14px;padding:13px 16px;margin:12px 0 12px 12%}
.assistant {background:#141f33;border:1px solid #293750;border-radius:14px;padding:15px 17px;margin:12px 12% 12px 0;line-height:1.65}
.source {background:#111b2c;border:1px solid #2c3b56;border-radius:10px;padding:10px;margin:7px 0}
.tag {color:#aab8ff;font-size:11px;font-weight:700}
div[data-testid="stChatInput"] textarea {background:#142037;color:#fff}
.stButton button {border-radius:10px}
</style>
""", unsafe_allow_html=True)

for key, default in {
    "session_id": None,
    "filename": None,
    "page_count": 0,
    "chunk_count": 0,
    "messages": [],
    "last_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def clear_local_session():
    sid = st.session_state.session_id
    if sid:
        try:
            requests.delete(f"{API_BASE_URL}/session/{sid}", timeout=20)
        except requests.RequestException:
            pass
    st.session_state.session_id = None
    st.session_state.filename = None
    st.session_state.page_count = 0
    st.session_state.chunk_count = 0
    st.session_state.messages = []
    st.session_state.last_result = None


with st.sidebar:
    st.markdown("## ✳ PaperTrail AI")
    st.caption("Research paper intelligence")
    st.markdown("---")
    st.markdown("### Your document")
    pdf = st.file_uploader("Upload one research paper", type=["pdf"], accept_multiple_files=False)
    if pdf is not None and pdf.name != st.session_state.filename:
        with st.spinner("Extracting, chunking and indexing your paper..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/upload",
                    files={"file": (pdf.name, pdf.getvalue(), pdf.type or "application/pdf")},
                    timeout=600,
                )
                response.raise_for_status()
                data = response.json()
                st.session_state.session_id = data["session_id"]
                st.session_state.filename = data.get("filename", pdf.name)
                st.session_state.page_count = data.get("page_count", 0)
                st.session_state.chunk_count = data.get("chunk_count", 0)
                st.session_state.messages = []
                st.session_state.last_result = None
                st.success("Paper indexed. Start chatting!")
            except requests.RequestException as exc:
                detail = ""
                if getattr(exc, "response", None) is not None:
                    try:
                        detail = exc.response.json().get("detail", "")
                    except Exception:
                        detail = exc.response.text[:500]
                st.error(f"Upload failed: {detail or exc}")

    if st.session_state.session_id:
        st.markdown(
            f"""<div class="block">
            <b>📄 {html.escape(st.session_state.filename or "Research paper")}</b>
            <div class="muted">{st.session_state.page_count} pages · {st.session_state.chunk_count} chunks · In-memory session</div>
            </div>""",
            unsafe_allow_html=True,
        )
        if st.button("＋ New paper / clear session", use_container_width=True):
            clear_local_session()
            st.rerun()
    st.markdown("---")
    st.caption("Your PDF and vector index are held in backend memory only. They are not saved to a database.")

main, insights = st.columns([1.7, 1], gap="large")

with main:
    st.caption("YOUR RESEARCH, UNDERSTOOD")
    st.title("Ask better questions.\nFind answers in your paper.")
    st.markdown('<p class="muted">Upload a research paper and ask questions. Answers are generated from retrieved evidence and include page references.</p>', unsafe_allow_html=True)

    if not st.session_state.session_id:
        st.info("Upload a PDF from the left sidebar to start a paper-specific conversation.")
    else:
        st.markdown(f"**Now exploring:** {st.session_state.filename}")
    st.markdown("### Conversation")

    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="user"><div class="tag">YOU</div>{html.escape(message["content"])}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant"><div class="tag">✳ PAPERTRAIL AI</div>{message["content"]}</div>', unsafe_allow_html=True)
            for src in message.get("sources", []):
                page = src.get("page_number", "?")
                chunk = src.get("chunk_index", "?")
                text = html.escape(src.get("text", "")[:650])
                st.markdown(
                    f'<div class="source"><span class="tag">PAGE {page} · CHUNK {chunk}</span><div class="muted" style="margin-top:6px">{text}</div></div>',
                    unsafe_allow_html=True,
                )

    prompt = st.chat_input("Ask anything about your research paper...", disabled=not bool(st.session_state.session_id))
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Retrieving evidence, reranking and generating your answer..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/query",
                    json={"session_id": st.session_state.session_id, "query": prompt},
                    timeout=600,
                )
                response.raise_for_status()
                result = response.json()
                st.session_state.last_result = result
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.get("answer", "The backend returned an empty answer."),
                    "sources": result.get("sources", []),
                })
            except requests.RequestException as exc:
                detail = ""
                if getattr(exc, "response", None) is not None:
                    try:
                        detail = exc.response.json().get("detail", "")
                    except Exception:
                        detail = exc.response.text[:500]
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"**Request failed:** {detail or str(exc)}",
                    "sources": [],
                })
        st.rerun()

with insights:
    st.markdown("### Run insights")
    result = st.session_state.last_result or {}
    metrics = result.get("metrics", {})
    a, b = st.columns(2)
    a.metric("Retrieved", metrics.get("retrieved", "—"))
    b.metric("Reranked", metrics.get("reranked", "—"))
    coverage = metrics.get("grounding_coverage")
    st.metric("Grounding coverage", f"{coverage:.1f}%" if isinstance(coverage, (int, float)) else "—")
    st.caption("LLM-assessed claim support; not a guarantee of truth.")
    st.markdown("### RAG execution trace")
    trace = result.get("trace", [])
    if trace:
        for step in trace:
            st.markdown(f"**✓ {step.get('name', 'Step')}**")
            st.caption(step.get("details", ""))
    else:
        st.caption("The trace will appear after your first question.")
    st.markdown("### Evidence & trust")
    validation = result.get("citation_validation", {})
    if validation:
        st.write("Citation validation:", "Valid" if validation.get("is_valid") else "Needs review")
        st.write("Retry used:", "Yes" if result.get("retry_attempted") else "No")
    else:
        st.caption("Citation and grounding checks appear after an answer.")
    if st.session_state.messages:
        transcript = "\n\n".join(
            f"{'You' if m['role']=='user' else 'PaperTrail AI'}: {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button("Download conversation", transcript, "papertrail_chat.txt", "text/plain", use_container_width=True)
