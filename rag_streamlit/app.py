# ───────────────────────── app.py ─────────────────────────
from logger_utils import log_dialogue
import os, streamlit as st
os.environ["STREAMLIT_WATCH_SUPPORT"] = "false"

from main_utils import prepare_documents, load_llm, ask, prettify_answer

PDF_FOLDER = "policies"                           # ← your folder
st.set_page_config("RAG assistant", layout="wide")
st.title("📚 Local RAG assistant")

# ── one-time initialisation ───────────────────────────────
if "index" not in st.session_state:
    with st.spinner("Loading vector store …"):
        idx, ch, meta, emb = prepare_documents(PDF_FOLDER)
        llm = load_llm()
        st.session_state.update({
            "index":  idx,
            "chunks": ch,
            "meta":   meta,
            "embedder": emb,
            "llm":    llm,
            "history": []           # ← keep entire chat
        })

# ── ask a question ────────────────────────────────────────
query = st.text_input("Ask a question about your PDFs:")
if query:
    with st.spinner("💡 Thinking …"):
        raw_answer = ask(
            query,
            st.session_state.embedder,
            st.session_state.index,
            st.session_state.chunks,
            st.session_state.meta,
            st.session_state.llm
        )

        # logging query and answer
        log_dialogue(query, raw_answer)


    pretty = prettify_answer(raw_answer)

    # show *current* answer
    st.markdown("### Answer", unsafe_allow_html=True)
    st.markdown(pretty, unsafe_allow_html=True)

    # store in history (raw → keep colour tags)
    st.session_state.history.append((query, pretty))

# ── render chat history below the input box ───────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown("#### 🔁 Conversation history")

    # show latest first (feel free to reverse ↓ if you prefer oldest first)
    for q, a in reversed(st.session_state.history):
        with st.expander(f"💬 {q}", expanded=False):
            st.markdown(a, unsafe_allow_html=True)
