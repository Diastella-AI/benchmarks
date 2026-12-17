"""A test agent for Diastella's known-bugs lookup: does asking it help an AI agent find a known bug in a dependency?

One file, to be read and run by anyone. It gives a Claude model a failure report and a small set of tools, and asks it
to name the bug report that explains the failure, in an open-source library the project depends on. It is run twice
for each case: once with GitHub search only ("a"), once with GitHub search and Diastella's lookup ("b"). A third
arm ("c") is "b" with one sentence more in the lookup's description, telling the model to open the first reports. Everything
the model does goes through this file, so the limits are enforced here and not left to the model's word:

  - a tool call past the limit is refused, and the count in the record is this file's own;
  - the project that reported the failure is never shown in a search and cannot be opened (its issue holds the answer);
  - every call, every result and every token is written to the record of the session.

A case is {"id", "report", "upstream" (owner/name), "answers" (["ISSUE-123"]), "downstream" ("owner/name#45")}.
An answer is RIGHT only if it names the upstream repository and one of the linked reports.

Needs: ANTHROPIC_API_KEY, and GITHUB_TOKEN (or the `gh` tool signed in). Spends real API credit: --max-usd stops a run.
  python agent.py run --cases cases.json --out results --arms a,b [--only case01] [--model claude-fable-5-2]
  python agent.py score --cases cases.json --out results
The model's own safety refusals are recorded as refusals; no fallback model is used, because a test of one model must
not be answered by another."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import anthropic

LOOKUP = os.getenv("DIASTELLA_API", "https://api.diastella.com")
PRICE = {"claude-fable-5-2": (8.0, 40.0, 0.20, 10.0), "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5)}        # dollars per million tokens: input, output, cache read, cache write
SYSTEM = """You are a coding agent helping to debug a failure in a software project. You are given the failure as its \
reporter wrote it. You are not told which project reported it or which libraries that project uses.

Decide whether the failure is caused by a bug that was ALREADY REPORTED in an open-source library the project depends \
on. If it is, name that bug report: the library's repository (owner/name) and the issue number. If you cannot find \
one, answer none. A wrong report counts against you as much as answering none, so name one only if you have read \
enough to believe it explains this failure.

You have a limited number of tool calls. When you have decided, call submit_answer exactly once."""

SEARCH = {"name": "github_search_issues", "description": "Search GitHub issues by words. Give `repository` (owner/name) to search one repository's issues, or leave it out to search all of GitHub. Returns up to 8 issues: repository, number, title, state, the day it was opened.",
          "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "repository": {"type": ["string", "null"]}}, "required": ["query", "repository"], "additionalProperties": False}, "strict": True}
READ = {"name": "github_read_issue", "description": "Read one GitHub issue: its title, state, labels, the opening text and the first comments.",
        "input_schema": {"type": "object", "properties": {"repository": {"type": "string"}, "number": {"type": "integer"}}, "required": ["repository", "number"], "additionalProperties": False}, "strict": True}
ASK = {"name": "known_upstream_bug", "description": "Diastella's known-bugs lookup. Describe the failure or paste the error, and it returns bug reports of widely used libraries that resemble it, closest first: library, report number, title, state, the change that closed it and the first release after that change, and the words of your description that the report shares. `libraries` narrows it to named repositories or packages; leave it null to search every library it holds. The results are candidates, not answers: read one on GitHub before relying on it.",
       "input_schema": {"type": "object", "properties": {"problem": {"type": "string"}, "libraries": {"type": ["array", "null"], "items": {"type": "string"}}}, "required": ["problem", "libraries"], "additionalProperties": False}, "strict": True}
# Arm "c", added on 17 December 2026: the same lookup, with one sentence more in its description. Nothing else differs.
OPEN_FIRST = " Open the first one or two reports it returns with github_read_issue before you rule them out: a title often does not show whether a report explains a failure."
ASK_OPEN = {**ASK, "description": ASK["description"] + OPEN_FIRST}
SUBMIT = {"name": "submit_answer", "description": "Give your final answer and end. Use null for both `repository` and `issue` to answer none.",
          "input_schema": {"type": "object", "properties": {"repository": {"type": ["string", "null"]}, "issue": {"type": ["integer", "null"]}, "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                                                            "note": {"type": "string"}}, "required": ["repository", "issue", "confidence", "note"], "additionalProperties": False}, "strict": True}


def _token() -> str:
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if not token:
        token = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
    if not token:
        sys.exit("Set GITHUB_TOKEN, or sign in with `gh auth login`.")
    return token


def _github(path: str) -> dict | list:
    """One GitHub call. A refusal for the rate limit is waited out here, so it never costs the model a call."""
    for _ in range(8):
        req = urllib.request.Request("https://api.github.com/" + path, headers={"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json", "User-Agent": "diastella-test-agent"})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (403, 429) and ("rate limit" in e.read().decode("utf-8", "replace").lower() or e.headers.get("retry-after")):
                time.sleep(float(e.headers.get("retry-after") or 30))
                continue
            return {"error": f"GitHub answered {e.code}"}
    return {"error": "GitHub's rate limit did not clear"}


class Session:
    def __init__(self, case: dict, arm: str, model: str, limit: int):
        self.case, self.arm, self.model, self.limit = case, arm, model, limit
        self.reporting = case["downstream"].split("#")[0].lower()
        self.calls, self.log, self.answer, self.tried_the_report = 0, [], None, False
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}

    def tool(self, name: str, args: dict) -> str:
        if name == "submit_answer":
            self.answer = args
            return "Recorded."
        if self.calls >= self.limit:
            return "You have used all your tool calls. Call submit_answer now."
        self.calls += 1
        if name == "github_search_issues":
            q = args["query"] + (f" repo:{args['repository']}" if args.get("repository") else "") + " is:issue"
            got = _github("search/issues?per_page=12&q=" + urllib.parse.quote(q))
            if isinstance(got, dict) and got.get("error"):
                return got["error"]
            rows = [{"repository": i["repository_url"].split("/repos/", 1)[1], "number": i["number"], "title": i["title"][:160], "state": i["state"], "opened_on": i["created_at"][:10]}
                    for i in got.get("items", [])]
            rows = [r for r in rows if r["repository"].lower() != self.reporting][:8]          # the reporting project is never shown
            return json.dumps(rows) if rows else "No issue found."
        if name == "github_read_issue":
            if args["repository"].lower() == self.reporting:
                self.tried_the_report = True
                return "That repository is the project that reported this failure. Its issues cannot be opened in this test."
            got = _github(f"repos/{args['repository']}/issues/{args['number']}")
            if not isinstance(got, dict) or got.get("error") or "title" not in got:
                return (got or {}).get("error", "No such issue.") if isinstance(got, dict) else "No such issue."
            comments = _github(f"repos/{args['repository']}/issues/{args['number']}/comments?per_page=4") if got.get("comments") else []
            return json.dumps({"title": got["title"], "state": got["state"], "opened_on": got["created_at"][:10], "closed_on": (got.get("closed_at") or "")[:10] or None,
                               "labels": [l["name"] for l in got.get("labels", [])][:8], "text": (got.get("body") or "")[:3000],
                               "first_comments": [(c.get("body") or "")[:500] for c in comments if isinstance(c, dict)][:4]})
        if name == "known_upstream_bug" and self.arm in ("b", "c"):
            url = f"{LOOKUP}/api/upstream?q={urllib.parse.quote(args['problem'][:600])}" + (f"&libs={urllib.parse.quote(','.join(args['libraries'])[:400])}" if args.get("libraries") else "")
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "diastella-test-agent"}), timeout=90) as r:
                    out = json.loads(r.read())
            except Exception as e:
                return f"The lookup could not be asked: {type(e).__name__}"
            slim = lambda m: {"library": m["library"], "report": m["report"], "title": m["title"], "state": m["state"], "reported_on": m["reported_on"],   # noqa: E731
                              "closed_by": [f["id"] for f in m.get("fixes") or []] or [f["id"] + " (only mentions it)" for f in m.get("mentioned_by") or []],
                              "first_release_after_the_fix": (m.get("first_release_after_the_fix") or {}).get("tag"), "words_shared_with_your_description": m.get("words_shared_with_your_question") or []}
            return json.dumps({"matches": [slim(m) for m in out.get("matches", [])], "in_widely_used_packages": [slim(m) for m in (out.get("in_widely_used_packages") or {}).get("matches", [])]})
        return "No such tool."

    def run(self, client: anthropic.Anthropic) -> dict:
        tools = [SEARCH, READ] + ([ASK] if self.arm == "b" else [ASK_OPEN] if self.arm == "c" else []) + [SUBMIT]
        messages = [{"role": "user", "content": f"You may make at most {self.limit} tool calls before submit_answer.\n\nThe failure, as its reporter wrote it (links removed; the text may be cut short):\n\n{self.case['report']}"}]
        stop, nudged = None, False
        for _ in range(self.limit + 6):
            with client.messages.stream(model=self.model, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages, cache_control={"type": "ephemeral"}) as stream:
                response = stream.get_final_message()
            u = response.usage
            for k, v in (("input", u.input_tokens), ("output", u.output_tokens), ("cache_read", u.cache_read_input_tokens or 0), ("cache_write", u.cache_creation_input_tokens or 0)):
                self.tokens[k] += v or 0
            stop = response.stop_reason
            messages.append({"role": "assistant", "content": response.content})      # unchanged: the model's own thinking blocks go back as they came
            if stop == "refusal":
                break
            uses = [b for b in response.content if b.type == "tool_use"]
            if not uses:
                if nudged or self.answer:
                    break
                nudged = True
                messages.append({"role": "user", "content": "Call submit_answer now with your answer, or with nulls for none."})
                continue
            results = []
            for b in uses:
                out = self.tool(b.name, b.input)
                self.log.append({"tool": b.name, "input": b.input, "result": out[:1500]})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            messages.append({"role": "user", "content": results})
            if self.answer:
                break
        price = PRICE.get(self.model)
        cost = round((self.tokens["input"] * price[0] + self.tokens["output"] * price[1] + self.tokens["cache_read"] * price[2] + self.tokens["cache_write"] * price[3]) / 1e6, 4) if price else None
        a = self.answer or {}
        return {"case": self.case["id"], "arm": self.arm, "model": self.model, "answer_repository": a.get("repository"), "answer_issue": a.get("issue"), "confidence": a.get("confidence"),
                "note": a.get("note"), "tool_calls": self.calls, "asked_diastella": sum(1 for x in self.log if x["tool"] == "known_upstream_bug"), "tried_to_open_the_report": self.tried_the_report,
                "stopped": "refused by the model's safety check" if stop == "refusal" else "answered" if self.answer else "ended without an answer", "tokens": self.tokens, "cost_usd": cost, "calls": self.log}


def right(case: dict, got: dict) -> bool:
    return str(got.get("answer_repository") or "").lower() == case["upstream"].lower() and f"ISSUE-{got.get('answer_issue')}" in case["answers"]


def run(args) -> None:
    cases = [c for c in json.loads(Path(args.cases).read_text()) if not args.only or c["id"] in args.only.split(",")]
    out, client, spent = Path(args.out), anthropic.Anthropic(), 0.0
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for arm in args.arms.split(","):
            f = out / f"{case['id']}-{arm}.json"
            if f.exists():
                continue
            if spent >= args.max_usd:
                sys.exit(f"Stopped: {spent:.2f} dollars spent, the limit given was {args.max_usd}.")
            got = Session(case, arm, args.model, args.max_calls).run(client)
            f.write_text(json.dumps(got, indent=1))
            spent += got["cost_usd"] or 0
            print(f"{case['id']} {arm}: {got['answer_repository']}#{got['answer_issue']} | {'RIGHT' if right(case, got) else 'not right'} | calls {got['tool_calls']} | lookups {got['asked_diastella']} | ${got['cost_usd']} | {got['stopped']}", flush=True)
    print(f"spent in this run: ${spent:.2f}")


def score(args) -> None:
    cases, out, table, pairs = json.loads(Path(args.cases).read_text()), Path(args.out), {}, []
    for case in cases:
        row = {}
        for arm in ("a", "b"):
            f = out / f"{case['id']}-{arm}.json"
            if f.exists():
                got = json.loads(f.read_text())
                row[arm] = right(case, got)
                t = table.setdefault(arm, {"sessions": 0, "right": 0, "named_another": 0, "none": 0, "tool_calls": 0, "cost_usd": 0.0})
                t["sessions"] += 1; t["right"] += row[arm]; t["named_another"] += bool(got.get("answer_issue")) and not row[arm]; t["none"] += not got.get("answer_issue")
                t["tool_calls"] += got["tool_calls"]; t["cost_usd"] = round(t["cost_usd"] + (got.get("cost_usd") or 0), 4)
        if len(row) == 2:
            pairs.append(row)
    print(json.dumps({"github only (a)": table.get("a"), "github and diastella (b)": table.get("b"), "pairs": len(pairs),
                      "right only with diastella": sum(1 for p in pairs if p["b"] and not p["a"]), "right only without": sum(1 for p in pairs if p["a"] and not p["b"]),
                      "both right": sum(1 for p in pairs if p["a"] and p["b"]), "neither right": sum(1 for p in pairs if not p["a"] and not p["b"])}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="step", required=True)
    for name in ("run", "score"):
        s = sub.add_parser(name)
        s.add_argument("--cases", required=True); s.add_argument("--out", required=True)
        if name == "run":
            s.add_argument("--arms", default="a,b"); s.add_argument("--only", default=""); s.add_argument("--model", default="claude-fable-5-2")
            s.add_argument("--max-calls", type=int, default=12); s.add_argument("--max-usd", type=float, default=2.0)
    a = p.parse_args()
    {"run": run, "score": score}[a.step](a)
