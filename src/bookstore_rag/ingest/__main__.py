"""CLI: python -m bookstore_rag.ingest [pdf_dir] [--index-dir DIR]"""
import argparse
import dataclasses
import sys
from pathlib import Path

from ..config import load_settings
from ..embeddings import Embedder, OllamaEmbedder
from ..errors import OllamaUnavailable
from ..ontology import Ontology
from .pipeline import build_index


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(prog="python -m bookstore_rag.ingest")
    ap.add_argument("pdf_dir", nargs="?", type=Path, default=settings.data_dir)
    ap.add_argument("--index-dir", type=Path, default=settings.index_dir)
    args = ap.parse_args(argv)
    settings = dataclasses.replace(settings, index_dir=args.index_dir)
    embedder = embedder or OllamaEmbedder(settings.ollama_host, settings.embed_model)
    try:
        onto = Ontology.load(settings.ontology_path)
        index = build_index(args.pdf_dir, settings, onto, embedder)
    except (ValueError, OllamaUnavailable, FileNotFoundError) as exc:
        print(f"Chyba: {exc}", file=sys.stderr)
        return 1
    print(f"Hotovo: {len(index.chunks)} chunks z {args.pdf_dir} -> {settings.index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
