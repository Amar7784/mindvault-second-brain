"""Search, cited answers, refusals, vault isolation and memory."""
from app.llm import REFUSAL


def test_answer_is_grounded_and_cited(brain):
    r = brain.ask("travel", "What time does my flight to Lisbon leave?")
    assert not r.refused
    assert "07:40" in r.answer and "[1]" in r.answer
    assert r.sources[0].document == "flight-confirmation.png"
    assert r.sources[0].method == "ocr" and r.sources[0].file_url.endswith("flight-confirmation.png")


def test_answer_from_scanned_pdf_cites_page(brain):
    r = brain.ask("product-team", "What is the first response time for P1 incidents?")
    assert not r.refused
    assert r.sources[0].document == "support-agreement-scan.pdf" and r.sources[0].page == 1


def test_off_topic_question_is_refused(brain):
    r = brain.ask("travel", "What is the capital of Australia?")
    assert r.refused and r.answer == REFUSAL and r.sources == []


def test_vaults_are_isolated(brain):
    assert not brain.ask("product-team", "How much is the Team plan per month?").refused
    assert brain.ask("travel", "How much is the Team plan per month?").refused


def test_hybrid_search_reports_both_rankings(brain):
    hits = brain.vaults.get("product-team").search("Who owns offline mode?")
    assert hits[0].keyword_rank is not None and hits[0].vector_rank is not None
    assert 0 <= hits[-1].relevance <= hits[0].relevance <= 1


def test_search_modes(brain):
    v = brain.vaults.get("travel")
    for mode in ("keyword", "vector", "hybrid"):
        assert v.search("hotel check-in time", mode=mode)[0].chunk.document == "hotel-booking.pdf"


def test_remember_note_is_used_and_stays_in_its_vault(brain):
    r = brain.ask("travel", "Remember that Sam is allergic to peanuts")
    assert r.remembered and "allergic to peanuts" in r.remembered["text"]
    answer = brain.ask("travel", "What is Sam allergic to?")
    assert not answer.refused and "peanuts" in answer.answer
    assert answer.sources[0].kind == "memory"
    assert brain.ask("product-team", "What is Sam allergic to?").refused


def test_follow_up_uses_the_chat(brain):
    first = brain.ask("travel", "What time does my flight to Lisbon leave?")
    follow = brain.ask("travel", "And when does it land?", chat_id=first.chat_id)
    assert not follow.refused and "10:15" in follow.answer
    assert follow.query != "And when does it land?"  # rewritten into a standalone search
    chat = brain.memory.for_vault("travel").chat(first.chat_id)
    assert len(chat["turns"]) == 4


def test_chats_are_per_vault(brain):
    r = brain.ask("travel", "Which restaurant did Sofia recommend for dinner?")
    assert brain.memory.for_vault("travel").chat(r.chat_id)
    assert brain.memory.for_vault("product-team").chat(r.chat_id) is None


def test_model_refusal_is_respected(brain):
    class Shy:
        def rewrite(self, message, history):
            return message

        def answer(self, *args, **kwargs):
            return "I don't know based on this vault."

    brain.generator = Shy()
    assert brain.ask("travel", "What time does my flight to Lisbon leave?").refused


def test_wrong_person_is_refused(brain):
    # The dinner tip came from Sofia; Marta never recommended a restaurant.
    assert brain.ask("travel", "Which restaurant did Marta recommend?").refused


def test_chat_model_path_with_a_stub_model(brain):
    """The real-LLM path (Gemini, OpenAI, Claude, Ollama) without network: a stub model."""
    from app.llm import _ChatGenerator

    class Stub(_ChatGenerator):
        max_tokens = 200
        prompts = []

        def complete(self, system, prompt, max_tokens):
            self.prompts.append((system, prompt))
            if "standalone" in system.lower():
                return "When does the flight to Lisbon land?"
            return "It lands at 10:15 local time. [1]"

    stub = Stub()
    brain.generator = stub
    first = brain.ask("travel", "What time does my flight to Lisbon leave?")
    follow = brain.ask("travel", "And when does it land?", chat_id=first.chat_id)
    assert follow.query == "When does the flight to Lisbon land?"
    assert follow.answer.endswith("[1]") and follow.sources[0].document == "flight-confirmation.png"
    assert "[1]" in stub.prompts[-1][1] and "flight-confirmation.png" in stub.prompts[-1][1]


def test_missing_keys_give_clear_errors(settings):
    import pytest

    from app.google_ai import ConfigError
    from app.llm import build_generator

    for provider in ("openai", "anthropic"):
        with pytest.raises(ConfigError):
            build_generator(settings.model_copy(update={"llm_provider": provider}))


def test_remember_turn_is_not_used_as_search_context(brain):
    saved = brain.ask("travel", "Remember that Sam is allergic to peanuts")
    r = brain.ask("travel", "What is Sam allergic to?", chat_id=saved.chat_id)
    assert r.query == "What is Sam allergic to?" and "peanuts" in r.answer
