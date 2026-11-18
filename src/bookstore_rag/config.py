import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class Settings:
    ollama_host: str = "http://localhost:11434"
    embed_model: str = "bge-m3"
    llm_model: str = "qwen2.5:3b"
    top_k: int = 5
    sim_threshold: float = 0.45
    boost: float = 0.25
    chunk_size: int = 800
    chunk_overlap: int = 120
    data_dir: Path = ROOT / "data" / "pdfs"
    index_dir: Path = ROOT / "data" / "index"
    ontology_path: Path = ROOT / "bookstore.owl"
    synonyms_path: Path = ROOT / "synonyms.yaml"


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    d = Settings()
    return Settings(
        ollama_host=env.get("OLLAMA_HOST", d.ollama_host),
        embed_model=env.get("EMBED_MODEL", d.embed_model),
        llm_model=env.get("LLM_MODEL", d.llm_model),
        sim_threshold=float(env.get("SIM_THRESHOLD", d.sim_threshold)),
        top_k=int(env.get("TOP_K", d.top_k)),
    )
