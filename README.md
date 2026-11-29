# Bookstore RAG

Lokálna RAG aplikácia, ktorá odpovedá na otázky o knihách. Kombinuje dva zdroje: PDF dokumenty (vektorové a BM25 vyhľadávanie) a ontológiu knihkupectva `bookstore.owl` (SPARQL fakty, triedy a entity). Všetko beží offline cez [Ollama](https://ollama.com).

## Spustenie (macOS)

Potrebujeme **Python 3.11+** (systémový `python3` z Xcode je 3.9 a nestačí): `brew install python@3.12`.

```bash
# 1. závislosti
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Ollama + modely (Ollama appku stiahneš z ollama.com/download)
ollama pull bge-m3        # embeddingy (multilingválne)
ollama pull qwen2.5:7b    # generátor

# 3. PDF do data/pdfs/, potom index
PYTHONPATH=src python -m bookstore_rag.ingest data/pdfs

# 4. aplikácia
LLM_MODEL=qwen2.5:7b python -m streamlit run app.py

# 5. evaluácia (voliteľné, zapíše eval/results.md)
python -m eval.run_eval            # --no-judge preskočí LLM-as-judge
```

Testy (bez Ollamy): `pytest`

## Konfigurácia

| premenná | default | význam |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | adresa Ollamy |
| `EMBED_MODEL` | `bge-m3` | embedding model (po zmene treba prebudovať index) |
| `LLM_MODEL` | `qwen2.5:3b` | generátor; lepšia slovenčina: `qwen2.5:7b` (treba ~5 GB voľnej RAM) |
| `SIM_THRESHOLD` | `0.45` | prah cosine podobnosti (kalibrovaný pre `bge-m3`) |
| `TOP_K` | `5` | počet chunkov v odpovedi |

## Ako to funguje

```mermaid
flowchart LR
  PDF --> I[extrakcia + chunking] --> T[tagovanie entitami z ontológie] --> IDX[(index: vektory + chunky)]
  Q[otázka] --> L[entity linking] --> S[SPARQL fakty]
  L --> R[hybrid retrieval: vektory + BM25, RRF, boost, threshold]
  IDX --> R
  S --> P[prompt] 
  R --> P --> G[Ollama LLM] --> A[odpoveď s citáciami S1 / F1]
```

1. **Ingest:** z PDF sa vytiahne text po stranách a rozdelí sa na chunky po vetách (800 znakov, overlap 120). Každý chunk dostane tagy z ontológie, napr. `jrr_tolkien`, `Fantasy`, `Fiction`.
2. **Otázka:** v otázke sa nájdu entity ontológie (autori, tituly, žánre, jazyky). Pevné SPARQL šablóny k nim vrátia fakty a pri triedach započítajú aj podtriedy.
3. **Retrieval:** vektorové a BM25 výsledky sa spoja cez reciprocal rank fusion. Chunky s entitou z otázky dostanú boost a výsledky pod prahom podobnosti sa zahodia.
4. **Generovanie:** model odpovedá iba z faktov `[F1]` a zdrojov `[S1]`. Ak odpoveď v kontexte nie je, povie to.

Celá dokumentácia je v `docs/dokumentacia.docx`.

## Štruktúra

```
app.py                  Streamlit UI (Chat, Katalóg, Dokumenty, Správa)
bookstore.owl           ontológia
synonyms.yaml           SK/EN synonymá pre entity linking
src/bookstore_rag/      ontology, linker, facts, ingest/, embeddings, index, retrieval, prompt, generate, rag, catalog
eval/                   ground_truth.json, metrics.py, run_eval.py
tests/                  pytest (fake embedder a LLM)
```
