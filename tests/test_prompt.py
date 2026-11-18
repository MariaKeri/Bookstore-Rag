from bookstore_rag.models import Chunk, Fact, Hit
from bookstore_rag.prompt import FALLBACK, build


def hit(text, page=1):
    return Hit(Chunk(f"a.pdf:{page}:0", "a.pdf", page, text), 0.9, 0.8)


def test_best_hit_is_s1_and_facts_are_f1():
    msgs = build("Q?", [Fact("F1", "Hobbit costs 14.90.", "SELECT")],
                 [hit("best chunk", 1), hit("second chunk", 2)], [])
    body = msgs[-1]["content"]
    assert "[F1] Hobbit costs 14.90." in body
    assert body.index("[S1] a.pdf p.1: best chunk") < body.index("[S2] a.pdf p.2: second chunk")


def test_history_sits_between_system_and_final_user_message():
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    msgs = build("Q?", [], [hit("x")], hist)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]


def test_system_message_demands_context_only_answers_and_has_fallback():
    system = build("Q?", [], [hit("x")], [])[0]["content"]
    assert FALLBACK in system and "[S1]" in system and "[F1]" in system


def test_question_is_last_line_and_empty_sections_are_omitted():
    body = build("Aká je cena?", [], [hit("x")], [])[-1]["content"]
    assert body.splitlines()[-1] == "Aká je cena?"
    assert "Facts:" not in body and "Sources:" in body


def test_slovak_question_gets_explicit_slovak_not_czech_instruction():
    msgs = build("Aké fantasy knihy máte?", [], [hit("x")], [])
    assert "po slovensky" in msgs[-1]["content"] and "nie po česky" in msgs[-1]["content"]
    assert "never in Czech" in msgs[0]["content"]


def test_english_question_gets_english_instruction():
    body = build("Which fantasy books do you have?", [], [hit("x")], [])[-1]["content"]
    assert "Answer in English" in body and "po slovensky" not in body


def test_titles_and_names_must_be_copied_verbatim():
    system = build("Aké fantasy knihy máte?", [], [hit("x")], [])[0]["content"]
    assert "never translate" in system and "exactly" in system



def test_every_source_sentence_must_be_cited_and_gaps_not_narrated():
    system = build("Q?", [], [hit("x")], [])[0]["content"]
    assert "Every sentence" in system and "[S" in system
    assert "do not comment on what is missing" in system
    assert "only partly" not in system
