"""Read logs/evaluations.jsonl back and print what the evaluator has been saying.

This is the feedback loop that drives the prompt and retrieval changes listed in
prompts.REVISIONS: the log says which questions fail and why, the prompts change,
the next run says whether it helped.

Run:  uv run python -m career_agent.score_report
"""

from __future__ import annotations

from collections import Counter

from career_agent import scorelog
from career_agent.prompts import REVISIONS


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def report() -> None:
    rows = scorelog.load()
    if not rows:
        print(f"No evaluations logged yet at {scorelog.LOG_PATH}")
        return

    # One run is one call to CareerAgent.answer, so its attempts group together.
    runs: dict[str, list[dict]] = {}
    for row in rows:
        runs.setdefault(row.get("run_id", row.get("question", "")), []).append(row)

    first = [sorted(attempts, key=lambda r: r.get("attempt", 0))[0] for attempts in runs.values()]
    finals = [sorted(attempts, key=lambda r: r.get("attempt", 0))[-1] for attempts in runs.values()]

    print(f"{len(rows)} attempts across {len(runs)} runs\n")
    print(f"mean score, first attempt   {mean([row.get('score', 0) for row in first]):.2f}")
    print(f"mean score, final attempt   {mean([row.get('score', 0) for row in finals]):.2f}")
    print(f"grounded on first attempt   {mean([1.0 if row.get('grounded') else 0.0 for row in first]):.0%}")
    print(f"grounded on final attempt   {mean([1.0 if row.get('grounded') else 0.0 for row in finals]):.0%}")
    print(f"needed a retry              {mean([1.0 if len(a) > 1 else 0.0 for a in runs.values()]):.0%}")
    print(f"still failing when sent     {mean([0.0 if row.get('is_acceptable') else 1.0 for row in finals]):.0%}")
    print(f"mean attempts per run       {mean([float(len(a)) for a in runs.values()]):.2f}")

    runtimes = sorted({row.get("runtime", "unknown") for row in rows})
    if len(runtimes) > 1:
        print("\nby runtime:")
        for name in runtimes:
            subset = [r for r in runs.values() if r[0].get("runtime") == name]
            if not subset:
                continue
            starts = [attempts[0] for attempts in subset]
            print(f"  {name:<12} {len(subset):>2} runs  first attempt mean "
                  f"{mean([r.get('score', 0) for r in starts]):.2f}  "
                  f"{mean([float(len(a)) for a in subset]):.2f} attempts per run")

    gapped = [row for row in first if row.get("retrieval_gap")]
    if gapped:
        print(f"\nretrieval reported a gap on {len(gapped)} of {len(first)} questions, "
              f"mean score {mean([row.get('score', 0) for row in gapped]):.2f}")

    failures = [row for row in rows if not row.get("grounded", True)]
    if failures:
        print(f"\nUngrounded attempts ({len(failures)}), most recent first:")
        for row in list(reversed(failures))[:5]:
            print(f"  {row.get('score')}/10  {str(row.get('question'))[:60]}")
            print(f"         {str(row.get('feedback'))[:110]}")

    words = Counter()
    for row in rows:
        if not row.get("is_acceptable"):
            words.update(word for word in str(row.get("feedback", "")).lower().split() if len(word) > 6)
    if words:
        print("\nMost common terms in rejection feedback:")
        for word, count in words.most_common(8):
            print(f"  {count:>3}  {word}")

    print("\nPrompt revisions driven by this log:")
    for change, reason in REVISIONS:
        print(f"  - {change}\n      {reason}")


if __name__ == "__main__":
    report()
