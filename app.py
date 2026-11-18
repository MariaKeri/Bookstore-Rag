"""Streamlit UI: streamlit run app.py"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from bookstore_rag import catalog, rag  # noqa: E402
from bookstore_rag.config import load_settings  # noqa: E402
from bookstore_rag.embeddings import OllamaEmbedder  # noqa: E402
from bookstore_rag.errors import OllamaUnavailable  # noqa: E402
from bookstore_rag.index import IndexStale  # noqa: E402
from bookstore_rag.ingest.pipeline import build_index  # noqa: E402
from bookstore_rag.models import Filters  # noqa: E402
from bookstore_rag.ontology import Ontology  # noqa: E402
from bookstore_rag.retrieval import RetrievalConfig  # noqa: E402

HISTORY_TURNS = 6  # keep the context budget small for a 3B model
INGEST_HINT = "Spusti `python -m bookstore_rag.ingest data/pdfs` alebo nahraj PDF v záložke Správa."

settings = load_settings()
st.set_page_config(page_title="Bookstore RAG", page_icon="📚", layout="wide")


@st.cache_resource
def get_onto() -> Ontology:
    return Ontology.load(settings.ontology_path)


@st.cache_resource
def get_pipeline():
    return rag.build_pipeline(settings)


def render_sources(entities, facts, hits) -> None:
    with st.expander("Zdroje"):
        if entities:
            st.markdown("**Entity z ontológie:** " + ", ".join(f"`{e.label}` ({e.kind})" for e in entities))
        for f in facts:
            st.markdown(f"**[{f.id}]** {f.text}")
            st.code(f.sparql, language="sparql")
        for i, h in enumerate(hits, 1):
            st.markdown(
                f"**[S{i}]** {h.chunk.source}, s. {h.chunk.page} · skóre {h.score:.4f} · cosine {h.vec_score:.2f}"
            )
            st.caption(h.chunk.text)
        if not (entities or facts or hits):
            st.caption("Nič relevantné sa nenašlo.")


def pick(label: str, options: list[tuple[str, str]]):
    names = dict(options)
    return st.sidebar.selectbox(
        label, [None, *names], format_func=lambda v: "— všetko —" if v is None else names[v]
    )


onto = get_onto()
pipeline, pipeline_error = None, None
try:
    pipeline = get_pipeline()
except FileNotFoundError:
    pipeline_error = f"Index ešte neexistuje. {INGEST_HINT}"
except (IndexStale, OllamaUnavailable) as exc:
    pipeline_error = f"{exc} {INGEST_HINT if isinstance(exc, IndexStale) else ''}"

st.sidebar.header("Filtre")
filters = Filters(
    genre=pick("Žáner", catalog.genre_options(onto)),
    language=pick("Jazyk", catalog.language_options(onto)),
    author=pick("Autor", catalog.author_options(onto)),
)
st.sidebar.header("Retrieval")
top_k = st.sidebar.slider("Top-k chunkov", 1, 10, settings.top_k)
use_onto = st.sidebar.toggle("Použiť ontológiu", value=True)
cfg = RetrievalConfig(k=top_k, use_ontology=use_onto, boost=settings.boost, threshold=settings.sim_threshold)

st.title("📚 Bookstore RAG")
chat_tab, catalog_tab, docs_tab, admin_tab = st.tabs(["Chat", "Katalóg", "Dokumenty", "Správa"])
# Outside the tabs st.chat_input is pinned to the bottom of the page, below the conversation.
question = st.chat_input("Opýtaj sa na knihy, autorov alebo dokumenty…", disabled=pipeline is None)

with chat_tab:
    if pipeline_error:
        st.error(pipeline_error)
    messages = st.session_state.setdefault("messages", [])
    for m in messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(*m["sources"])
    if question and pipeline:
        history = [{"role": m["role"], "content": m["content"]} for m in messages[-HISTORY_TURNS:]]
        with st.chat_message("user"):
            st.markdown(question)
        messages.append({"role": "user", "content": question})
        with st.chat_message("assistant"):
            try:
                ans = pipeline.ask(question, filters, history, cfg)
                text = st.write_stream(ans.tokens)
                text = text if isinstance(text, str) else "".join(map(str, text))
                sources = (ans.entities, ans.facts, ans.hits)
                render_sources(*sources)
                messages.append({"role": "assistant", "content": text, "sources": sources})
            except (OllamaUnavailable, ValueError) as exc:
                st.error(str(exc))
                messages.pop()

with catalog_tab:
    rows = catalog.filter_rows(catalog.catalog_rows(onto), filters)
    st.caption(f"{len(rows)} kníh podľa filtrov v bočnom paneli (dáta priamo z ontológie)")
    st.dataframe(
        pd.DataFrame([{k: v for k, v in r.items() if k not in catalog.HIDDEN_COLUMNS} for r in rows]),
        hide_index=True, width="stretch",
    )

with docs_tab:
    pdfs = sorted(settings.data_dir.glob("*.pdf")) if settings.data_dir.exists() else []
    st.caption(f"{len(pdfs)} PDF v {settings.data_dir}")
    if pipeline:
        by_source = defaultdict(list)
        for c in pipeline.index.chunks:
            by_source[c.source].append(c)
        for source, chunks in sorted(by_source.items()):
            with st.expander(f"{source} · {len(chunks)} chunkov"):
                for c in chunks[:25]:
                    st.caption(f"s. {c.page} · tagy: {', '.join(c.tags) or '—'}")
                    st.write(c.text)
    else:
        for p in pdfs:
            st.write(f"- {p.name}")

with admin_tab:
    uploads = st.file_uploader("Pridať PDF", type="pdf", accept_multiple_files=True)
    if st.button("Uložiť a prebudovať index"):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        for f in uploads or []:
            (settings.data_dir / Path(f.name).name).write_bytes(f.getvalue())
        try:
            with st.spinner("Indexujem… (embeddingy cez Ollamu môžu chvíľu trvať)"):
                idx = build_index(
                    settings.data_dir, settings, onto,
                    OllamaEmbedder(settings.ollama_host, settings.embed_model),
                )
            st.cache_resource.clear()
            st.success(f"Index hotový: {len(idx.chunks)} chunkov. Obnov stránku.")
            if idx.skipped:
                st.warning("Preskočené PDF bez textovej vrstvy (sken?): " + ", ".join(idx.skipped))
        except (ValueError, OllamaUnavailable) as exc:
            st.error(str(exc))
