import re


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of the top-k retrieved items that are relevant (divided by k)."""
    if k <= 0:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in relevant) / k


def fact_recall(facts_text: str, expected: list[str]) -> float:
    """Share of expected strings (e.g. titles) present in the ontology facts."""
    if not expected:
        return 0.0
    return sum(1 for e in expected if e in facts_text) / len(expected)


def faithfulness_prompt(answer: str, context: str) -> list[dict]:
    """LLM-as-judge prompt: is every claim in the answer supported by the context?"""
    return [
        {"role": "system", "content": (
            "You are a strict grader. Reply with a single digit: 1 if every claim in the "
            "ANSWER is supported by the CONTEXT, otherwise 0."
        )},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nScore (0 or 1):"},
    ]


def parse_judgement(text: str) -> int | None:
    m = re.search(r"(?<!\d)([01])(?!\d)", text)
    return int(m.group(1)) if m else None
