"""Answer-quality checks: run a fixed set of questions with known answers through the app.

    python -m app.evals                 # full pipeline + retrieval comparison, exits 1 below the bar
    python -m app.evals --min-accuracy 0.9

Each case either expects an answer (the document it should come from and text the answer must
contain) or a refusal (off-topic questions, and questions whose answer lives in another vault).
Run it in CI before every deploy: a change to chunking, prompts, models or thresholds that makes
answers worse fails the build instead of reaching users.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .brain import SecondBrain
from .config import ROOT, Settings, get_settings
from .memory import MemoryManager

EVAL_FILE = ROOT / "data" / "eval" / "eval_set.json"

# Retrieval setups compared side by side: (label, search mode, rerank?)
RETRIEVAL_SETUPS = [("keyword (BM25)", "keyword", False), ("vector", "vector", False),
                    ("hybrid (RRF)", "hybrid", False), ("hybrid + rerank", "hybrid", True)]


@dataclass
class Report:
    cases: int = 0
    answer_ok: int = 0
    refusal_ok: int = 0
    refusal_cases: int = 0
    failures: list[dict] = field(default_factory=list)
    retrieval: dict[str, dict] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        return (self.answer_ok + self.refusal_ok) / self.cases if self.cases else 0.0


def load_cases(path: Path = EVAL_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def run(brain: SecondBrain, cases: list[dict], k: int = 4) -> Report:
    report = Report(cases=len(cases))
    for case in cases:  # 1. the whole pipeline, as a user would see it
        result = brain.ask(case["vault"], case["question"])
        if case.get("expect_refusal"):
            report.refusal_cases += 1
            ok = result.refused
            report.refusal_ok += ok
        else:
            docs = {s.document for s in result.sources}
            ok = (not result.refused and case["expect_document"] in docs
                  and any(t.lower() in result.answer.lower() for t in case["expect_text"]))
            report.answer_ok += ok
        if not ok:
            report.failures.append({"vault": case["vault"], "question": case["question"], "answer": result.answer})

    answerable = [c for c in cases if not c.get("expect_refusal")]
    for label, mode, rerank in RETRIEVAL_SETUPS:  # 2. retrieval alone, per setup
        hit1 = hitk = rr = 0.0
        for case in answerable:
            hits = brain.vaults.get(case["vault"]).search(case["question"], mode=mode, use_reranker=rerank)
            ranked = list(dict.fromkeys(h.chunk.document for h in hits))  # unique documents, in order
            if ranked[:1] == [case["expect_document"]]:
                hit1 += 1
            if case["expect_document"] in ranked[:k]:
                hitk += 1
            if case["expect_document"] in ranked:
                rr += 1 / (ranked.index(case["expect_document"]) + 1)
        n = len(answerable) or 1
        report.retrieval[label] = {"hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n}
    return report


def print_report(report: Report) -> None:
    answerable = report.cases - report.refusal_cases
    print(f"\nEnd to end: {report.answer_ok}/{answerable} answers correct and cited, "
          f"{report.refusal_ok}/{report.refusal_cases} refusals correct, accuracy {report.accuracy:.0%}")
    print("\nRetrieval (documents ranked for the answerable questions):")
    keys = list(next(iter(report.retrieval.values())).keys())
    print(f"  {'setup':<18}" + "".join(f"{k:>9}" for k in keys))
    for label, row in report.retrieval.items():
        print(f"  {label:<18}" + "".join(f"{row[k]:>9.2f}" for k in keys))
    for f in report.failures:
        print(f"\nFAILED [{f['vault']}] {f['question']}\n  got: {f['answer']}")


def eval_brain(settings: Settings, memory_dir: Path) -> SecondBrain:
    """A brain with throwaway memory, so evals never touch real chats or notes."""
    return SecondBrain(settings, memory=MemoryManager(memory_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the answer-quality checks.")
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--cases", type=Path, default=EVAL_FILE)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = run(eval_brain(get_settings(), Path(tmp)), load_cases(args.cases))
    print_report(report)
    passed = report.accuracy >= args.min_accuracy and report.refusal_ok == report.refusal_cases
    print(f"\n{'PASS' if passed else 'FAIL'} (bar: accuracy >= {args.min_accuracy:.0%} and every refusal correct)")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
