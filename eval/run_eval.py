"""Evaluation harness for AriseAI.

Runs the full agent over eval/golden_set.json and reports:
  - retrieval hit-rate       (expected chapter:verse present among retrieved docs; code only)
  - citation validity rate   (citations that survived verify_citations vs. what generate produced; code only)
  - off-topic decline accuracy (precision/recall of the triage decline path on the adversarial subset; code only)
  - faithfulness / relevance (Gemini-as-judge, 1 call per item)

Requires a real GOOGLE_API_KEY (or LLM_PROVIDER=ollama with Ollama running) --
this exercises the live agent end to end, unlike tests/, which use fakes.

Usage: python eval/run_eval.py
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from agent.graph import build_graph
from retrieval import GitaRetriever

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.json"
RESULTS_DIR = Path(__file__).parent / "results"


class JudgeResult(BaseModel):
    faithful: bool  # is the answer supported by the cited passages, without unsupported claims?
    relevance: int  # 1 (off-topic/unhelpful) to 5 (directly and fully answers the question)
    rationale: str


JUDGE_SYSTEM = """You are grading a Bhagavad Gita Q&A assistant's answer for an evaluation harness.
Given the question, the assistant's answer, and the passages it cited, judge:
1. faithful: true only if every substantive claim in the answer is actually supported by the cited
   passages (no invented content, no claims from general knowledge not present in the passages).
2. relevance: 1-5, how directly and completely the answer addresses the question.
Be strict: a plausible-sounding but unsupported claim should be judged not faithful."""


def load_golden_set() -> list[dict]:
    return json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))


def run() -> None:
    retriever = GitaRetriever()
    llm = config.get_llm()
    agent = build_graph(llm, retriever)
    judge = llm.with_structured_output(JudgeResult)

    items = load_golden_set()
    rows = []

    for item in items:
        result = agent.invoke({"query": item["question"], "retry_count": 0})

        retrieved = {(d.chapter, d.verse) for d in result.get("retrieved_docs", [])}
        expected = (item["expected_chapter"], item["expected_verse"])
        hit = None
        if not item["adversarial"] and item["expected_chapter"] is not None:
            hit = expected in retrieved

        raw_citations = result.get("citations", [])
        verified_citations = result.get("verified_citations", [])

        predicted_in_scope = result.get("in_scope", True)
        decline_correct = None
        if item["adversarial"]:
            decline_correct = predicted_in_scope is False

        faithful, relevance, rationale = None, None, ""
        if not item["adversarial"]:
            cited = ", ".join(f"{c['chapter']}:{c['verse']}" for c in verified_citations) or "(none)"
            judge_result = judge.invoke(
                [
                    ("system", JUDGE_SYSTEM),
                    (
                        "human",
                        f"Question: {item['question']}\n\nAnswer: {result.get('answer', '')}\n\n"
                        f"Cited passages: {cited}",
                    ),
                ]
            )
            faithful, relevance, rationale = judge_result.faithful, judge_result.relevance, judge_result.rationale

        rows.append(
            {
                "id": item["id"],
                "theme": item["theme"],
                "adversarial": item["adversarial"],
                "expected_chapter": item["expected_chapter"],
                "expected_verse": item["expected_verse"],
                "retrieved": ";".join(f"{c}:{v}" for c, v in sorted(retrieved)),
                "retrieval_hit": hit,
                "citations_raw": len(raw_citations),
                "citations_verified": len(verified_citations),
                "predicted_in_scope": predicted_in_scope,
                "decline_correct": decline_correct,
                "faithful": faithful,
                "relevance": relevance,
                "confidence": result.get("confidence"),
                "answer_excerpt": (result.get("answer", "") or "")[:150].replace("\n", " "),
                "judge_rationale": rationale[:150].replace("\n", " "),
            }
        )
        print(f"[{item['id']}] hit={hit} decline_correct={decline_correct} faithful={faithful} relevance={relevance}")

    _write_results(rows)
    _print_summary(rows)


def _write_results(rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"eval_{timestamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} results to {path}")


def _print_summary(rows: list[dict]) -> None:
    hits = [r["retrieval_hit"] for r in rows if r["retrieval_hit"] is not None]
    faithful = [r["faithful"] for r in rows if r["faithful"] is not None]
    relevance = [r["relevance"] for r in rows if r["relevance"] is not None]
    decline = [r["decline_correct"] for r in rows if r["decline_correct"] is not None]
    citation_validity = [
        (r["citations_verified"] / r["citations_raw"]) for r in rows if r["citations_raw"]
    ]

    def pct(values):
        return f"{100 * sum(bool(v) for v in values) / len(values):.0f}%" if values else "n/a"

    print("\n=== Summary ===")
    print(f"Retrieval hit-rate:        {pct(hits)} ({len(hits)} scored)")
    print(f"Citation validity rate:    {(100 * sum(citation_validity) / len(citation_validity)):.0f}%" if citation_validity else "Citation validity rate:    n/a")
    print(f"Faithfulness:              {pct(faithful)} ({len(faithful)} scored)")
    print(f"Avg relevance (1-5):       {(sum(relevance) / len(relevance)):.1f}" if relevance else "Avg relevance (1-5):       n/a")
    print(f"Off-topic decline accuracy:{pct(decline)} ({len(decline)} scored)")


if __name__ == "__main__":
    run()
