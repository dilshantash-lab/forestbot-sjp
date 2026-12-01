import json
import re
import time
from pathlib import Path
from urllib.parse import unquote_plus

import streamlit as st
from groq import Groq
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------
# 0. Settings (change these here if needed)
# ---------------------------------------------------------------
PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
INDEX_NAME = "forest-bot-index"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"   # must match the model used to build the index
GROQ_MODEL = "openai/gpt-oss-120b"
TOP_K = 10                   # how many chunks are finally sent to the model
FETCH_K = 30                 # how many chunks are fetched from Pinecone before filtering
MAX_PER_DOC = 3              # at most this many chunks from one document (stops one paper filling every slot)
MAX_CONTEXT_CHARS = 10500    # keeps the request small enough for Groq's free limits
MAX_SOURCES_SHOWN = 3
DEFAULT_MIN_SCORE = 0.0

# The document set (Pinecone namespace) made by reindex.py
NAMESPACE = "clean_v2"      # made by reindex.py version 3 (has titles + authors). The old set is "clean".
NAMESPACE_LABEL = "clean text v2 (titles + authors)"

NO_INFO_MESSAGE = (
    "ඔබේ ප්‍රශ්නයට අදාළ තොරතුරු දැනට ForestBot.SJP හි ලේඛන ගබඩාවේ සොයාගත නොහැකි විය.\n\n"
    "*The indexed documents do not contain enough information to answer this question.*"
)
EMPTY_REPLY_MESSAGE = (
    "⚠️ The language model returned an empty reply. Please ask again or rephrase the question."
)

SYSTEM_INSTRUCTION = (
    "You are ForestBot.SJP, an academic assistant for Sri Lankan forestry, "
    "environmental law and environmental science.\n"
    "Rules:\n"
    "1. Use ONLY the facts in the numbered context sources. Do not add outside "
    "knowledge, and never guess section numbers, fines or figures.\n"
    "2. When you state a fact, cite its source number like [1].\n"
    "3. Be specific about WHERE and WHAT each fact refers to. Name the exact place, "
    "park, species, Act or study (and the document title) that the source is about. "
    "If the source text does not name the specific place or park, say so clearly, "
    "for example 'the source does not name the park'. Never present a finding about one "
    "place as if it applied to all of Sri Lanka.\n"
    "4. If the context only partly answers the question, answer the supported part "
    "and clearly say what is not covered.\n"
    "5. If the question is only a topic or keywords (for example 'life cycle assessment'), "
    "treat it as 'What do the sources say about this topic?' and summarise what the "
    "context says about it.\n"
    "6. Reply with exactly NO_INFO only if the context contains nothing at all related "
    "to the question.\n"
    "7. Reply in the same language as the question. If the question is in English, answer "
    "in English even when some sources are in Sinhala. Keep act names, section numbers "
    "and amounts exactly as written in the context.\n"
    "8. SECTION NUMBERS: whenever a fact comes from an Act, Ordinance, regulation or "
    "guideline, state the section / regulation / condition number exactly as it appears in "
    "the context text (for example 'Forest Ordinance, section 6(2)'). Use only numbers that "
    "are really visible in the context. If the number is not visible in the retrieved text, "
    "write 'section number not shown in the retrieved text' instead of guessing.\n"
    "9. Name each document by the title and author written in its source header "
    "(for example: Title - Author, page 12). Never replace the title with a file name.\n"
    "10. CITATIONS: after each fact write the source number in square brackets like [1] or "
    "[2][4], using plain ASCII brackets only. Cite only sources that really contain the fact. "
    "Never cite a source that does not mention the place or topic asked about."
)

WORD = re.compile(r"^[\(\[\"'“‘]?[A-Za-z][A-Za-z0-9'’\-/]*[\)\]\"'”’.,;:!?]*$")
NUMBER = re.compile(r"^[\(\[]?[0-9][0-9.,%/\-]*[\)\]]?[.,;:]?$")

# Nice document titles (made by make_titles.py). If the file is missing, file names are used.
try:
    TITLES = json.loads(Path(__file__).with_name("titles.json").read_text(encoding="utf-8"))
except Exception:
    TITLES = {}

# ---------------------------------------------------------------
# 1. Page configuration + session state
# ---------------------------------------------------------------
st.set_page_config(page_title="ForestBot.SJP", page_icon="🌲", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------
# 2. Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.title("🌲 ForestBot.SJP")
    st.markdown("**AI-Powered Forestry and Environmental Science Assistant**")
    st.markdown("---")

    if st.button("➕ Start New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.subheader("📜 Chat History")
    user_queries = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    if user_queries:
        for idx, q in enumerate(reversed(user_queries), 1):
            short_q = q[:30] + "..." if len(q) > 30 else q
            st.caption(f"{idx}. {short_q}")
    else:
        st.info("No chat history in this session yet.")

    st.markdown("---")
    with st.expander("⚙️ Advanced (for testing)"):
        show_debug = st.checkbox("Show retrieval details", value=True)
        min_score = st.slider(
            "Minimum relevance score", 0.0, 0.9, DEFAULT_MIN_SCORE, 0.05,
            help="Chunks scoring below this are ignored. Keep it at 0 unless "
                 "off-topic chunks are being used.",
        )
    st.caption("University of Sri Jayewardenepura | Academic Research Project")

namespace = NAMESPACE

# ---------------------------------------------------------------
# 3. Title
# ---------------------------------------------------------------
st.title("🌲 ForestBot.SJP")
st.subheader("Interactive Knowledge Assistant for Sri Lankan Forestry and Environmental Science")
st.markdown("---")


# ---------------------------------------------------------------
# 4. Engines (loaded once)
# ---------------------------------------------------------------
@st.cache_resource
def setup_engines():
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    groq_client = Groq(api_key=GROQ_API_KEY)
    return embed_model, index, groq_client


with st.spinner("Connecting Pinecone Cloud Vector Store and Groq Engine..."):
    embed_model, pinecone_index, groq_client = setup_engines()

st.caption(f"Connected to Pinecone index `{INDEX_NAME}` | Groq model: `{GROQ_MODEL}`")


# ---------------------------------------------------------------
# 5. Helper functions
# ---------------------------------------------------------------
def get_chunk_text(meta):
    """Get the real text of a chunk from Pinecone metadata (LlamaIndex stores it in _node_content)."""
    text = meta.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    raw = meta.get("_node_content")
    if raw:
        try:
            return json.loads(raw).get("text", "").strip()
        except Exception:
            return ""
    return ""


def looks_readable(text, min_ratio=0.5):
    """False for garbled text (broken symbols instead of words)."""
    if text.count("�") / max(len(text), 1) > 0.02:
        return False
    tokens = text.split()
    if len(tokens) < 5:
        return True
    good = sum(1 for t in tokens if WORD.match(t) or NUMBER.match(t))
    return good / len(tokens) >= min_ratio


def clean_name(file_name):
    raw = str(file_name)
    if raw in TITLES and TITLES[raw]:
        return TITLES[raw]
    name = unquote_plus(str(file_name))
    for ext in (".pdf", ".docx", ".txt"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
    return name.replace("_", " ").strip()


def build_llm_history(history, max_pairs=2):
    """Earlier question/answer pairs, for follow-up questions.
    Only exchanges that got a REAL answer are kept. 'No information' replies are
    never sent back, because the model would copy them again and again."""
    pairs = []
    for i in range(len(history) - 1):
        a, b = history[i], history[i + 1]
        if a["role"] == "user" and b["role"] == "assistant" and b.get("ok"):
            pairs.append((a["content"], b["content"]))
    msgs = []
    for question, answer in pairs[-max_pairs:]:
        msgs.append({"role": "user", "content": question})
        msgs.append({"role": "assistant", "content": answer})
    return msgs


# ---------------------------------------------------------------
# 6. Show previous messages
# ---------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.markdown("---")
            st.markdown("##### 📚 **Sources & References Cited:**")
            st.markdown(message["sources"])
        if show_debug and message.get("debug_note"):
            with st.expander("🔎 Retrieval details"):
                if message.get("debug"):
                    st.table(message["debug"])
                st.text(message["debug_note"])

# ---------------------------------------------------------------
# 7. Handle a new question
# ---------------------------------------------------------------
if prompt := st.chat_input("Ask ForestBot.SJP any Forestry and Environmental Science question..."):
    history_before = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and preparing the answer..."):
            # --- Search Pinecone ---
            query_vector = embed_model.encode(prompt).tolist()
            results = None
            search_error = None
            for attempt in range(1, 4):          # try up to 3 times if Pinecone is busy
                try:
                    results = pinecone_index.query(
                        vector=query_vector,
                        top_k=FETCH_K,
                        include_metadata=True,
                        namespace=namespace,
                    )
                    break
                except Exception as e:
                    search_error = f"{type(e).__name__}: {str(e)[:200]}"
                    time.sleep(2 * attempt)
            matches = results.get("matches", []) if results else []

            context_blocks = []
            used_sources = []        # (file, page) in score order, no repeats
            source_by_no = {}        # source number -> (file, page)
            debug_rows = []
            seen_texts = set()
            per_doc = {}
            total_chars = 0

            for match in matches:
                meta = match.get("metadata", {}) or {}
                score = float(match.get("score", 0))
                file_name = meta.get("doc_title") or clean_name(meta.get("file_name", "Unknown document"))
                page = meta.get("page_label", meta.get("page_number", "-"))
                text = get_chunk_text(meta)

                doc_key = meta.get("file_name", file_name)
                status = "no"
                if len(context_blocks) >= TOP_K:
                    status = "not needed"
                elif per_doc.get(doc_key, 0) >= MAX_PER_DOC:
                    status = "same doc limit"
                elif not text:
                    status = "no text"
                elif not looks_readable(text):
                    status = "garbled"
                elif score >= min_score and text not in seen_texts:
                    if total_chars + len(text) <= MAX_CONTEXT_CHARS:
                        seen_texts.add(text)
                        per_doc[doc_key] = per_doc.get(doc_key, 0) + 1
                        total_chars += len(text)
                        source_by_no[len(context_blocks) + 1] = (file_name, page)
                        context_blocks.append(
                            f"[Source {len(context_blocks) + 1}] ({file_name}, page {page})\n{text}"
                        )
                        if (file_name, page) not in used_sources:
                            used_sources.append((file_name, page))
                        status = "yes"

                debug_rows.append({
                    "score": round(score, 3),
                    "document": file_name[:60],
                    "page": str(page),
                    "used": status,
                })

            # --- Ask Groq (only if we found something readable) ---
            answer = NO_INFO_MESSAGE
            sources_text = ""
            answer_ok = False
            notes = [
                f"document set: {NAMESPACE_LABEL}",
                f"chunks sent to the model: {len(context_blocks)} ({total_chars} characters)",
            ]
            if search_error:
                notes.append("Pinecone error: " + search_error)
            elif not matches:
                notes.append("Pinecone returned no matches (is this document set empty?)")

            if context_blocks:
                notes.append("first chunk starts: " + context_blocks[0][:300].replace("\n", " "))
                context = "\n\n---\n\n".join(context_blocks)
                messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
                messages += build_llm_history(history_before)
                messages.append({
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {prompt}\nAnswer:",
                })
                try:
                    completion = groq_client.chat.completions.create(
                        messages=messages,
                        model=GROQ_MODEL,
                        temperature=0.1,
                    )
                    choice = completion.choices[0]
                    reply = (choice.message.content or "").strip()
                    notes.append(f"model finish reason: {choice.finish_reason}")
                    notes.append("model reply starts: " + (reply[:80] or "(empty)"))
                    if not reply:
                        answer = EMPTY_REPLY_MESSAGE
                    elif not reply.startswith("NO_INFO"):
                        reply = re.sub(r"[【\[]\s*(?:Source\s*)?(\d+)\s*[】\]]", r"[\1]", reply)
                        answer = reply
                        answer_ok = True
                        cited = []
                        for n in re.findall(r"\[(\d+)\]", reply):
                            src = source_by_no.get(int(n))
                            if src and src not in cited:
                                cited.append(src)
                        shown = cited if cited else used_sources
                        notes.append(f"sources cited in answer: {len(cited)}")
                        for file_name, page in shown[:MAX_SOURCES_SHOWN]:
                            sources_text += f"• **{file_name}**  \n"
                            if str(page) not in ("-", ""):
                                sources_text += f"  📄 Page: {page}  \n"
                            sources_text += "\n"
                except Exception as e:
                    answer = (
                        "⚠️ The language model could not answer right now "
                        "(possibly a rate limit). Please wait a minute and try again.\n\n"
                        f"`{type(e).__name__}: {str(e)[:200]}`"
                    )
                    notes.append(f"error: {type(e).__name__}")
            elif search_error:
                answer = ("⚠️ The document database (Pinecone) is busy or temporarily "
                          "unavailable. Please wait a minute and ask again.")
                notes.append("the model was not asked because the search failed")
            else:
                notes.append("no readable chunk was found, so the model was not asked")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources_text,
        "debug": debug_rows,
        "debug_note": "\n".join(notes),
        "ok": answer_ok,
    })
    st.rerun()
