"""The eval set runs in CI: answer quality can't silently get worse."""
from app.evals import eval_brain, load_cases, run


def test_eval_set_passes(settings, tmp_path):
    cases = load_cases()
    assert len(cases) >= 20 and sum(bool(c.get("expect_refusal")) for c in cases) >= 5
    report = run(eval_brain(settings, tmp_path / "memory"), cases)
    assert report.refusal_ok == report.refusal_cases, report.failures
    assert report.accuracy >= 0.9, report.failures
    assert report.retrieval["hybrid + rerank"]["hit@4"] >= 0.9
