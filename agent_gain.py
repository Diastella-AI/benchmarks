"""Does asking Diastella's known-bugs lookup make a coding agent right more often? A run large enough to show a
large gain, on cases that are real failures.

The pilot of 16 December (the pilot below in the README, 12 cases) showed no gain and found that three of its twelve cases
were not failures at all: the benchmark's pairs are links between issues, and a link is not always a cause.

RULES, written on 17 December 2026 before any case was read or any session run:
 1. Cases: from the 297 fair pairs of the published benchmark, those whose report has a text of its own (at least 80
    characters beyond its title), whose title or first 1,500 characters show a failure (the pattern FAIL below) and
    whose title is not a notice (the pattern NOTICE below). The twelve cases of the pilot are left out. The rest are
    shuffled with the seed 20261217; at most 4 are taken for one library; the first 60 are the cases.
 2. Before any session, the builder reads each case's report ONCE, without looking at the linked bug, and leaves out
    any that is not a report of something failing (a question, a plan, a notice). Each reading is written in the
    record with its reason. Nothing else may remove a case.
 3. Each case is given to two sessions of the published test agent (test_agent.py), which enforces its
    own limits: 12 tool calls, the reporting project never shown. One arm has GitHub search only, the other GitHub
    search and Diastella's lookup. The model is Claude Sonnet 5.5: the model the product's own agents use, and an
    everyday model for coding agents.
 4. RIGHT, as in the test agent: the library of the pair and one of its linked reports. "None" is not right.
 5. THE BAR. A gain is SHOWN only if the second arm is right in more cases than the first and the 95% interval of the
    difference, with whole libraries as the unit, excludes zero. Otherwise: not established (never "does not help").
 6. Also counted, from the sessions' own records: in how many cases the lookup returned the linked report, and in how
    many of those the session gave it as its answer.
 7. Said beforehand: one model; the pairs are links, not always causes, even after rule 2; the lookup is the live
    service, which holds each library's reports as they stand today; about sixty cases can show a difference of
    fifteen points or more and cannot show a small one; the 24 libraries have been looked at before.
 8. It spends API credit. The first two sessions are run alone, their cost is said, and the rest are run only after
    the founder's word, under a limit in dollars that stops the run.

THE REPEAT, its rules written on 17 December 2026 after the first run was scored and before the repeat was started
(the founder's word: "yes go ahead", told about 3 dollars):
 9. The same 52 cases, the same test agent and model, each case once more in each arm, kept apart from the first run.
    Nothing about a case, the agent or the lookup is changed between the runs. (The lookup is the live service, whose
    stored reports can change from day to day; that is not controlled.)
10. Counted for the repeat alone, by rules 4 to 6. The gain is called REPEATED only if the repeat alone has more
    right answers with the lookup than without AND its interval by library excludes zero. Otherwise: not repeated.
11. Counted for both runs together: for each case and arm, the share of its two sessions that were right; the
    difference between the arms, and its 95% interval with whole libraries as the unit. Also: of the cases right
    only with the lookup in the first run, how many are so again.
12. Whatever the repeat gives is published beside the first run. The first run's result is not rewritten.

A THIRD ARM, its rules written on 17 December 2026 after both runs above were read
(results/agent-gain-turned-down-2026-12-17.json) and before any of its sessions (the founder's word: "yes go
ahead and run that test", told about 3.5 dollars):
13. What is tested: one sentence added to the lookup tool's description (OPEN_FIRST in the test agent): open the
    first one or two reports before ruling them out. In the two runs above, 20 of the 28 sessions that were handed
    the linked report and did not give it had never opened it.
14. NEW CASES. The sentence was chosen after reading sessions on the 52 cases above, so those cases cannot test it.
    Cases are drawn as in rule 1 from the pairs not drawn before, in the same seeded order, at most 4 for one
    library, up to 60, and read once as in rule 2. (The founder was told "the same 52 cases, run twice"; new cases at
    the same cost are the fairer test, and the change of design is said to him with the result.)
15. Each new case is given to two sessions, one after the other: the second arm as before ("b") and the third arm
    ("c"), identical but for that sentence. Same test agent, model and limits.
16. Counted: right answers in each arm (rule 4), the difference, its 95% interval with whole libraries as the unit;
    and, in the sessions whose lookup answer held the linked report, how many opened it and how many gave it.
17. THE BAR. The sentence "helps" only if the third arm has more right answers than the second and the interval
    excludes zero. Met: the sentence goes into the product's own tool description. Not met: not established, and
    nothing is changed.
18. Said beforehand: one run of each arm, and between the first run and the repeat above an arm moved by about three
    right answers by chance, so only a large gain can show; one model; the lookup is the live service.

THE THIRD ARM REPEATED, its rules written on 17 December 2026 after its first run was scored (10 right without the
sentence, 12 with it, interval 0.0 to 9.8: not established) and before the repeat started (the founder's word: "yes
go ahead with the repeat", told about 2.9 dollars):
19. The same 46 cases, both arms once more, nothing changed, kept apart from the first run.
20. Counted for the repeat alone as in rule 16; and for both runs together: for each case and arm the share of its
    two sessions that were right, the difference between the arms and its 95% interval with whole libraries as the
    unit; the same counts of opening and giving a returned linked report.
21. THE BAR FOR CHANGING THE PRODUCT: over both runs together the third arm has more right answers AND the interval
    excludes zero. Met: the sentence goes into the product's own tool description, and the record says it rests on
    46 cases and one model. Not met: not established, nothing is changed, and it is not run a third time.

Steps: `prepare` (the cases, by rule 1; answers kept out of the repository), `score` (the first run), `score repeat`,
`both`, `prepare open` (the new cases of rule 14), `score open`, `score open-repeat`, `both open`. The sessions are
the test agent's own `run`.
Run: uv run python agent_gain.py prepare | score | score repeat | both | prepare open | score open | score open-repeat | both open"""
import datetime
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
KEPT = Path(__file__).parent / "agent_gain"
PILOT = Path(__file__).parent / "agent_pilot" / "cases.json"
RECORD = Path(__file__).parent / "results" / "agent-gain-2026-12-17.json"
FAIL = re.compile(r"traceback|error|exception|panic|segfault|crash|fail(s|ed|ing|ure)?\b|raises?\b|broken|regression|not working|does ?n[o']t work|hangs?\b|time(s|d)? ?out|deadlock|leak", re.I)
NOTICE = re.compile(r"^\W*(release|roadmap|tracking|meta\b|rfc\b|chore|announce|status|plan\b|todo|checklist|upgrade|update|bump|support for|add |feat)", re.I)


def prepare() -> None:
    import benchmark_upstream as bu
    asked = json.loads(bu.GITHUB.read_text())
    pilot = {c["downstream"] for c in json.loads(PILOT.read_text())} if PILOT.exists() else set()
    fair = [r for r in bu.pairs() if r["linked_later"] and bu.EQUAL in asked.get(r["downstream"], {})]
    rows = [r for r in fair if r["report"] and len(r["report"]) > len(r["title"]) + 80 and FAIL.search(r["title"] + "\n" + r["report"][:1500])
            and not NOTICE.search(r["title"]) and r["downstream"] not in pilot]
    random.Random(20261217).shuffle(rows)
    per, cases = {}, []
    for r in rows:
        if per.get(r["upstream"], 0) >= 4:
            continue
        per[r["upstream"]] = per.get(r["upstream"], 0) + 1
        cases.append({"id": f"case{len(cases) + 1:02d}", "report": r["report"][:2400], "title": r["title"], "upstream": r["upstream"], "answers": r["answers"], "downstream": r["downstream"]})
        if len(cases) == 60:
            break
    KEPT.mkdir(parents=True, exist_ok=True)
    (KEPT / "cases.json").write_text(json.dumps(cases, indent=1))
    RECORD.write_text(json.dumps({"written_on": datetime.date.today().isoformat(), "state": "rules fixed and cases drawn by rule 1; no case read and no session run yet",
                                  "rules": __doc__.split("RULES,")[1].split("Steps:")[0].strip(), "fair_pairs": len(fair), "pairs_meeting_rule_1": len(rows),
                                  "cases_drawn": [c["id"] for c in cases], "cases_for_each_library": dict(sorted(per.items())), "model": "Claude Sonnet 5.5"}, indent=1))
    print(len(fair), "fair pairs;", len(rows), "meet rule 1;", len(cases), "cases drawn;", len(per), "libraries")


def prepare_open() -> None:
    """Rule 14: the next cases in the same seeded order, none of them drawn or seen before."""
    import benchmark_upstream as bu
    asked = json.loads(bu.GITHUB.read_text())
    pilot = {c["downstream"] for c in json.loads(PILOT.read_text())} if PILOT.exists() else set()
    drawn = {c["downstream"] for c in json.loads((KEPT / "cases.json").read_text())}
    fair = [r for r in bu.pairs() if r["linked_later"] and bu.EQUAL in asked.get(r["downstream"], {})]
    rows = [r for r in fair if r["report"] and len(r["report"]) > len(r["title"]) + 80 and FAIL.search(r["title"] + "\n" + r["report"][:1500])
            and not NOTICE.search(r["title"]) and r["downstream"] not in pilot]
    random.Random(20261217).shuffle(rows)                       # the same order as `prepare`
    per, cases = {}, []
    for r in rows:
        if r["downstream"] in drawn or per.get(r["upstream"], 0) >= 4:
            continue
        per[r["upstream"]] = per.get(r["upstream"], 0) + 1
        cases.append({"id": f"open{len(cases) + 1:02d}", "report": r["report"][:2400], "title": r["title"], "upstream": r["upstream"], "answers": r["answers"], "downstream": r["downstream"]})
        if len(cases) == 60:
            break
    (KEPT / "cases_open.json").write_text(json.dumps(cases, indent=1))
    print(len(rows) - len(drawn), "pairs meeting rule 1 were not drawn before;", len(cases), "new cases drawn;", len(per), "libraries", dict(sorted(per.items())))


def score_open(again: bool = False) -> None:
    """Rules 16 and 17; with `again`, the repeat of rule 19."""
    import benchmark_memory as bm
    cases, out = json.loads((KEPT / "cases_open_read.json").read_text()), KEPT / ("results_open_repeat" if again else "results_open")
    right = lambda c, g: str(g.get("answer_repository") or "").lower() == c["upstream"].lower() and f"ISSUE-{g.get('answer_issue')}" in c["answers"]   # noqa: E731
    rows, held = [], {"b": [0, 0, 0], "c": [0, 0, 0]}          # for each arm: the lookup held the linked report; it was opened; it was given
    for c in cases:
        f = {arm: out / f"{c['id']}-{arm}.json" for arm in ("b", "c")}
        if not all(x.exists() for x in f.values()):
            continue
        got = {arm: json.loads(x.read_text()) for arm, x in f.items()}
        numbers = {int(a.split("-")[1]) for a in c["answers"]}
        for arm in ("b", "c"):
            seen = any(call.get("tool") == "known_upstream_bug" and any(lib.lower() == c["upstream"].lower() and rep in c["answers"]
                       for lib, rep in re.findall(r'"library": "([^"]+)", "report": "(ISSUE-\d+)"', str(call.get("result") or ""))) for call in got[arm].get("calls") or [])
            opened = any(call.get("tool") == "github_read_issue" and str(call["input"].get("repository", "")).lower() == c["upstream"].lower() and call["input"].get("number") in numbers for call in got[arm].get("calls") or [])
            held[arm][0] += seen; held[arm][1] += seen and opened; held[arm][2] += seen and right(c, got[arm])
        rows.append({"case": c["id"], "library": c["upstream"], "b": right(c, got["b"]), "c": right(c, got["c"]), "tool_calls": {arm: got[arm]["tool_calls"] for arm in ("b", "c")},
                     "cost_usd": round(sum(got[arm].get("cost_usd") or 0 for arm in ("b", "c")), 4)})
    n = len(rows)
    b, c3 = [float(r["b"]) for r in rows], [float(r["c"]) for r in rows]
    interval = bm.interval_by_project(c3, b, [r["library"] for r in rows], random.Random(7)) if n else None
    helps = bool(n and sum(c3) > sum(b) and interval[0] > 0)
    shape = lambda arm: {"the_lookup_returned_the_linked_report_in": held[arm][0], "of_those_opened": held[arm][1], "of_those_given": held[arm][2]}   # noqa: E731
    result = {"scored_on": datetime.date.today().isoformat(), "new_cases_with_both_sessions": n, "right_with_the_lookup_as_before": int(sum(b)), "right_with_the_added_sentence": int(sum(c3)),
              "right_only_with_the_sentence": sum(1 for r in rows if r["c"] and not r["b"]), "right_only_without_it": sum(1 for r in rows if r["b"] and not r["c"]),
              "difference": round((sum(c3) - sum(b)) / n, 4) if n else None, "interval_95_by_library": interval, "as_before": shape("b"), "with_the_sentence": shape("c"),
              "tool_calls": {arm: sum(r["tool_calls"][arm] for r in rows) for arm in ("b", "c")}, "spent_usd": round(sum(r["cost_usd"] for r in rows), 2),
              "the_bar": "the sentence helps" if helps else "not established", "by_case": rows}
    record = json.loads(RECORD.read_text())
    record["the_third_arm_on_new_cases"] = {**(record.get("the_third_arm_on_new_cases") or {}), "the_repeat" if again else "result": result}
    RECORD.write_text(json.dumps(record, indent=1))
    print("DONE", json.dumps({k: v for k, v in result.items() if k != "by_case"}, indent=1))


def both_open() -> None:
    """Rules 20 and 21: the third arm's two runs together."""
    import benchmark_memory as bm
    record = json.loads(RECORD.read_text())
    part = record["the_third_arm_on_new_cases"]
    first, again = {r["case"]: r for r in part["result"]["by_case"]}, {r["case"]: r for r in part["the_repeat"]["by_case"]}
    ids = [c for c in first if c in again]
    b = [(first[c]["b"] + again[c]["b"]) / 2 for c in ids]
    c3 = [(first[c]["c"] + again[c]["c"]) / 2 for c in ids]
    interval = bm.interval_by_project(c3, b, [first[c]["library"] for c in ids], random.Random(7))
    met = bool(sum(c3) > sum(b) and interval[0] > 0)
    add = lambda key, arm: {k: part["result"][key][k] + part["the_repeat"][key][k] for k in part["result"][key]}   # noqa: E731
    part["both_runs_together"] = {"cases": len(ids), "right_answers_of_all_sessions": {"the_lookup_as_before": int(sum(b) * 2), "with_the_added_sentence": int(sum(c3) * 2), "sessions_in_each_arm": len(ids) * 2},
                                  "difference_in_the_share_right": round((sum(c3) - sum(b)) / len(ids), 4), "interval_95_by_library": interval,
                                  "as_before": add("as_before", "b"), "with_the_sentence": add("with_the_sentence", "c"),
                                  "cases_where_an_arm_gave_a_different_verdict_in_the_two_runs": {"as_before": sum(1 for c in ids if first[c]["b"] != again[c]["b"]), "with_the_sentence": sum(1 for c in ids if first[c]["c"] != again[c]["c"])},
                                  "the_bar_for_changing_the_product": "met: the sentence goes into the tool's description" if met else "not established: nothing is changed"}
    RECORD.write_text(json.dumps(record, indent=1))
    print("DONE", json.dumps(part["both_runs_together"], indent=1))


def score(run: str = "") -> None:
    """Rules 4 to 6, from the sessions' own records. A case counts only when both of its sessions exist."""
    import benchmark_memory as bm
    cases, out = json.loads((KEPT / "cases_read.json").read_text()), KEPT / ("results_repeat" if run == "repeat" else "results")
    right = lambda c, g: str(g.get("answer_repository") or "").lower() == c["upstream"].lower() and f"ISSUE-{g.get('answer_issue')}" in c["answers"]   # noqa: E731
    rows, arms, offered, taken, stopped = [], {"a": [], "b": []}, 0, 0, {}
    for c in cases:
        f = {arm: out / f"{c['id']}-{arm}.json" for arm in ("a", "b")}
        if not all(x.exists() for x in f.values()):
            continue
        got = {arm: json.loads(x.read_text()) for arm, x in f.items()}
        for arm in ("a", "b"):
            arms[arm].append(got[arm])
            stopped[got[arm].get("stopped")] = stopped.get(got[arm].get("stopped"), 0) + 1
        seen = False                                            # did the lookup hand over a linked report in this case?
        for call in got["b"].get("calls") or []:
            if call.get("tool") == "known_upstream_bug":
                text = str(call.get("result") or "")
                seen = seen or (c["upstream"].lower() in text.lower() and any(f'"{a}"' in text for a in c["answers"]))
        offered += seen
        taken += seen and right(c, got["b"])
        rows.append({"case": c["id"], "library": c["upstream"], "a": right(c, got["a"]), "b": right(c, got["b"]), "the_lookup_returned_the_linked_report": seen})
    n = len(rows)
    a, b = [float(r["a"]) for r in rows], [float(r["b"]) for r in rows]
    interval = bm.interval_by_project(b, a, [r["library"] for r in rows], random.Random(7)) if n else None
    shown = bool(n and sum(b) > sum(a) and interval[0] > 0)
    table = lambda arm: {"sessions": len(arms[arm]), "right": int(sum(a if arm == "a" else b)), "named_another_report": sum(1 for g, r in zip(arms[arm], rows) if g.get("answer_issue") and not r[arm]),   # noqa: E731
                         "answered_none": sum(1 for g in arms[arm] if not g.get("answer_issue")), "tool_calls": sum(g["tool_calls"] for g in arms[arm]),
                         "cost_usd": round(sum(g.get("cost_usd") or 0 for g in arms[arm]), 2)}
    result = {"scored_on": datetime.date.today().isoformat(), "cases_with_both_sessions": n, "github_only": table("a"), "github_and_diastella": table("b"),
              "right_only_with_diastella": sum(1 for r in rows if r["b"] and not r["a"]), "right_only_without": sum(1 for r in rows if r["a"] and not r["b"]),
              "both_right": sum(1 for r in rows if r["a"] and r["b"]), "neither_right": sum(1 for r in rows if not r["a"] and not r["b"]),
              "difference_in_right_answers": round((sum(b) - sum(a)) / n, 4) if n else None, "interval_95_by_library": interval,
              "the_lookup_returned_the_linked_report_in": offered, "note_on_that_count": "a lower count: a session's record keeps the first 1,500 characters of each tool result, so a linked report further down an answer is not seen here", "and_the_session_gave_it_as_its_answer_in": taken, "how_sessions_ended": stopped,
              "the_bar": "a gain is shown" if shown else "not established", "by_case": rows}
    record = json.loads(RECORD.read_text())
    if run == "repeat":
        result["the_bar_for_a_repeat"] = "repeated" if shown else "not repeated"
        record["state"], record["the_repeat"] = "run, repeated and scored", result
    else:
        record["state"], record["result"] = "run and scored", {**result, **{k: v for k, v in (record.get("result") or {}).items() if k == "read_after_scoring_not_part_of_the_bar"}}
    RECORD.write_text(json.dumps(record, indent=1))
    print("DONE", json.dumps({k: v for k, v in result.items() if k != "by_case"}, indent=1))


def both() -> None:
    """Rule 11: the two runs together."""
    import benchmark_memory as bm
    record = json.loads(RECORD.read_text())
    first, again = {r["case"]: r for r in record["result"]["by_case"]}, {r["case"]: r for r in record["the_repeat"]["by_case"]}
    ids = [c for c in first if c in again]
    a = [(first[c]["a"] + again[c]["a"]) / 2 for c in ids]
    b = [(first[c]["b"] + again[c]["b"]) / 2 for c in ids]
    gained = [c for c in ids if first[c]["b"] and not first[c]["a"]]
    record["both_runs_together"] = {
        "cases": len(ids), "right_answers_of_all_sessions": {"github_only": int(sum(a) * 2), "github_and_diastella": int(sum(b) * 2), "sessions_in_each_arm": len(ids) * 2},
        "difference_in_the_share_right": round((sum(b) - sum(a)) / len(ids), 4),
        "interval_95_by_library": bm.interval_by_project(b, a, [first[c]["library"] for c in ids], random.Random(7)),
        "cases_right_only_with_the_lookup_in_the_first_run": len(gained),
        "of_those_right_only_with_the_lookup_again": sum(1 for c in gained if again[c]["b"] and not again[c]["a"]),
        "of_those_right_with_the_lookup_again_whatever_the_other_arm_did": sum(1 for c in gained if again[c]["b"]),
        "cases_where_an_arm_gave_a_different_verdict_in_the_two_runs": {"github_only": sum(1 for c in ids if first[c]["a"] != again[c]["a"]), "github_and_diastella": sum(1 for c in ids if first[c]["b"] != again[c]["b"])}}
    RECORD.write_text(json.dumps(record, indent=1))
    print("DONE", json.dumps(record["both_runs_together"], indent=1))


if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else ""
    {"prepare": prepare_open if which == "open" else prepare, "both": both_open if which == "open" else both,
     "score": (lambda: score_open(which == "open-repeat")) if which.startswith("open") else (lambda: score(which))}[sys.argv[1]]()
