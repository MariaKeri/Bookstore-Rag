from bookstore_rag.config import load_settings


def test_defaults():
    s = load_settings({})
    assert s.embed_model == "bge-m3"
    assert s.llm_model == "qwen2.5:3b"
    assert s.ollama_host == "http://localhost:11434"
    assert s.top_k == 5
    assert s.chunk_size == 800
    assert s.chunk_overlap == 120


def test_env_override():
    s = load_settings({"LLM_MODEL": "llama3.2:3b", "OLLAMA_HOST": "http://x:1"})
    assert s.llm_model == "llama3.2:3b"
    assert s.ollama_host == "http://x:1"


def test_threshold_and_top_k_from_env():
    s = load_settings({"SIM_THRESHOLD": "0.6", "TOP_K": "3"})
    assert s.sim_threshold == 0.6 and s.top_k == 3


def test_default_threshold_is_calibrated_for_bge_m3():
    assert load_settings({}).sim_threshold == 0.45
