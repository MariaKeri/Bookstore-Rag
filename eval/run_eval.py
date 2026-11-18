"""Evaluate retrieval and generation in three configurations.

Usage (from the project root): python -m eval.run_eval [--no-judge] [--questions eval/ground_truth.json]
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bookstore_rag.models import Filters  # noqa: E402
from bookstore_rag.prompt import FALLBACK  # noqa: E402
from bookstore_rag.retrieval import RetrievalConfig  # noqa: E402

from eval.metrics import fact_recall, faithfulness_prompt, parse_judgement, precision_at_k  # noqa: E402

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "vector": dict(use_bm25=False, use_ontology=False),
    "hybrid": dict(use_bm25=True, use_ontology=False),
    "hybrid+ontology": dict(use_bm25=True, use_ontology=True),
}


def _mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 3) if vals else None


def evaluate(pipeline, questions: list[dict], judge=None) -> list[dict]:
    rows = []
    for name, flags in CONFIGS.items():
        cfg = dataclasses.replace(pipeline.default_config(), **flags)
        prec, recall, faith = [], [], []
        for q in questions:
            ans = pipeline.ask(q["question"], Filters(), [], cfg)
            answer = "".join(ans.tokens)
            if q.get("relevant_sources"):
                retrieved = [f"{h.chunk.source}:{h.chunk.page}" for h in ans.hits]
                prec.append(precision_at_k(retrieved, set(q["relevant_sources"]), cfg.k))
            facts_text = "\n".join(f.text for f in ans.facts)
            if q.get("expected_facts"):
                recall.append(fact_recall(facts_text, q["expected_facts"]))
            context = "\n".join([facts_text, *(h.chunk.text for h in ans.hits)]).strip()
            if judge and context and answer.strip() != FALLBACK:
                faith.append(parse_judgement("".join(judge.stream(faithfulness_prompt(answer, context)))))
        rows.append({
            "config": name, "n": len(questions), "precision": _mean(prec),
            "fact_recall": _mean(recall), "faithfulness": _mean(faith),
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["| konfigurácia | otázky | precision@k | fact recall | faithfulness |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['n']} | {fmt(r['precision'])} | "
                     f"{fmt(r['fact_recall'])} | {fmt(r['faithfulness'])} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from bookstore_rag.config import load_settings
    from bookstore_rag.errors import OllamaUnavailable
    from bookstore_rag.index import IndexStale
    from bookstore_rag.rag import build_pipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=HERE / "ground_truth.json")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge faithfulness")
    args = ap.parse_args(argv)
    try:
        pipeline = build_pipeline(load_settings())
        questions = json.loads(args.questions.read_text(encoding="utf-8"))
        rows = evaluate(pipeline, questions, None if args.no_judge else pipeline.llm)
    except (FileNotFoundError, IndexStale, OllamaUnavailable) as exc:
        print(f"Chyba: {exc}", file=sys.stderr)
        return 1
    md = to_markdown(rows)
    (HERE / "results.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
