# Diastella benchmarks

[Diastella](https://diastella.com) keeps a failure memory for software projects: every past bug report linked to the
merged change that fixed it, the files that change touched and who wrote it. This repository holds the two
measurements behind the numbers on [diastella.com/agents](https://diastella.com/agents), with the code that produced
them and the result files, so that anyone can check them or run them again.

Both are replays on public GitHub history. No language model and no agent is involved; the only model is the small
embedding model behind search by meaning (all-MiniLM-L6-v2). Every search runs in [Qdrant](https://qdrant.tech).

## What was measured

### 1. Does the memory point at the file a real fix changed?

For each past bug that was closed by a merged change, the memory is cut back to the day the bug was reported. The
bug's own words are the question. A search scores when a fix it returns changed a source file that the real fix
changed. 9,863 bug reports were read from 24 projects; 3,183 bugs in 22 projects passed the filters and were replayed.

Right file among the first five returned:

| Method | Asked with the report | Asked with the title alone |
|---|---|---|
| Diastella's search (meaning and words, fused) | 34.4% | 37.3% |
| The same search, read as the hosted tool reads it | 35.2% | 36.8% |
| Meaning alone | 35.6% | 35.8% |
| Keywords alone | 27.8% | 34.6% |
| Rule: the files fixed most often | 16.4% | 16.4% |
| Rule: the most recent fixes | 12.4% | 12.4% |
| Random earlier fixes | 8.4% | 8.4% |
| Best possible from history | 64.5% | 64.5% |

What this shows: the search finds a right file about twice as often as the best of the three simple rules, and that
lead holds when whole projects, not single bugs, are the unit. What it does not show: the fused search is **not**
clearly better than meaning alone. It is 1.2 points below with reports and 1.5 above with titles, and neither
difference holds with projects as the unit.

A change we tested and did not make: weighting the search toward meaning (`tune_search.py`). A setting was chosen on
11 projects and checked on the other 11. Two settings tied when chosen, and on the held-out half neither could be told
from the search as it is, so the result is recorded as inconclusive and the search was left unchanged.

### 2. Is the answer in another repository?

A report filed in one project sometimes turns out to be a bug in a project it uses. GitHub records the link when the
downstream report mentions the upstream bug, and those links are the ground truth here: nobody labelled anything for
this test. Of 9,863 upstream bug reports, 1,021 are mentioned by an issue in another repository. The fair test is the
297 cases where the link was made on a later day than the report, so its writer had not yet named the upstream bug.
The question is the downstream report's title alone.

Linked upstream bug among the first five results, on those 297:

| Search | First five |
|---|---|
| Diastella's search, over the project's recent bug-labelled reports | 41.8% |
| Keywords alone, same reports | 37.7% |
| Meaning alone, same reports | 36.0% |
| Rule: the most recently reported bugs | 18.5% |
| By chance | 4.6% |
| GitHub's hybrid issue search, limited to the same bug label | 21.6% |
| GitHub's hybrid issue search, across all of the project's issues | 14.8% |

**What must be said with those numbers**

- The pools differ. Diastella holds at most the 480 most recent bug-labelled reports of a project; GitHub searches
  every issue opened before the date. On the 65 questions where both searched exactly the same reports: 49% against 31%.
- Most of the lead comes from the small prepared pool, not from a cleverer ranking: keywords alone score 37.7% on
  the same questions.
- A link is not proof of cause. Of 15 pairs read one by one, 12 were a real downstream symptom with an upstream cause.
- GitHub's search was given the title word for word, once. A person would rephrase a question that returned little.
- These are only cases someone eventually linked. The test says nothing about how often a failure has a known upstream
  cause, or about false alarms when it has none.

Neither measurement shows that a person or a coding agent fixes bugs faster with this memory. That has not been
measured, and Diastella does not claim it.

Every limit is listed in full inside each result file, under `limits`.

## Run it yourself

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, and the GitHub command `gh`, signed in (only public
data is read).

```
docker compose up -d                          # a local Qdrant on port 6333
uv sync

uv run python benchmark_memory.py fetch       # read the 24 projects from GitHub, kept under .cache/
uv run python benchmark_memory.py run         # store, replay, write results/memory-<date>.json

uv run python benchmark_upstream.py links     # read the cross-repository links from GitHub
uv run python benchmark_upstream.py run       # replay, write results/upstream-<date>.json
uv run python benchmark_upstream.py github 297   # the same questions to GitHub's own search (slow: its rate limits)

uv run python tune_search.py collect          # the weighting test
uv run python tune_search.py choose
```

Reading from GitHub is the slow part and is bounded by GitHub's rate limits. Your figures will differ a little from
the ones above: projects have gained and closed bug reports since 17 November 2026, and the search service does not
fix the order of records whose scores are exactly equal (about three bugs in three thousand change between two runs
on the same data).

## What is in this repository

| Path | What it is |
|---|---|
| `benchmark_memory.py` | The first measurement |
| `benchmark_upstream.py` | The second measurement, and the comparison with GitHub's search |
| `tune_search.py` | The weighting test, with its rules written before anything was scored |
| `diastella_bench/reader.py` | Reading a project's bug reports and fixes from GitHub |
| `diastella_bench/search.py` | The search in Qdrant: one collection, a tenant key per project, dense and BM25 vectors fused by reciprocal rank fusion |
| `diastella_bench/clean.py` | How the hosted tool cleans a piece of text |
| `results/` | The result files of 17 November 2026, as published |

`reader.py` and `search.py` are the parts of the hosted service that these measurements call, cut out unchanged in
what they do. The hosted service itself (the map of a repository, the AI agents, the address for coding agents) is not
in this repository.

## How this was checked, and what has not been done

- Both measurements were run again on 18 November 2026 from this repository alone, with none of the hosted service's
  code, on the GitHub data read the day before. Every figure above came out the same, except three in the first
  table that moved by 0.1 to 0.2 points (the order among equal scores, on one to three bugs of 3,183).
- Each result was checked by separate automated reviews: AI reviewers that did not write the code recomputed the
  figures and read the method for flaws. Several findings changed the published wording and are recorded in the
  result files. Where a file says "review" or "reviewers", that is what is meant.
- **No outside person has reviewed this work yet.** If you find a flaw, an issue here is the most useful thing you
  can give us.
- Two things found on the way that users of Qdrant may want to know. Weighted reciprocal rank fusion scored a record
  1 / (k − 1 + rank / weight) in the version used (1.19.1); `tune_search.py verify` checks this against the service.
  And the keyword statistics behind BM25 are counted over the whole collection, not per tenant, so results shift
  slightly with the set of projects stored.

## The agent pilot (16 December 2026): no gain shown

Does asking Diastella's known-bugs lookup help an AI coding agent find a known bug in a dependency? This is the first
test of that, and it did not show that it does.

**What was run.** Twelve of the 297 fair pairs of the benchmark above (a failure reported in one project, later linked
to a bug already reported in a library it uses), picked by a fixed seed, at most two for one library. Each was given
to two fresh sessions of Claude Fable 5.2 that shared nothing: one could search GitHub, the other could search GitHub
and also ask the lookup. Neither was told which library was involved or which project reported the failure. An answer
was right only if it named the linked report. The rules, the scoring and the twelve cases were fixed before any
session ran (`results/agent-pilot-2026-12-16.json` holds them, with every answer).

| | Right answers |
|---|---|
| GitHub search only | 3 of 12 |
| GitHub search and Diastella's lookup | 2 of 12 |

Both were right in 2 cases, neither in 9, one case was right only without the lookup, and none only with it. Twelve
cases cannot establish a difference in either direction, and no rate should be quoted from this.

**What went differently from the rules as first written** (all in the record): sessions running at once had GitHub
searches refused for its rate limit, so a retry rule was added after sixteen sessions and eight sessions were run
again; the count of right answers is the same with their first answers. One second run exceeded its limit of calls;
its answer was not right. The lookup was asked with `curl`, and in six sessions one of its answers was lost while the
session tried to parse it.

**What it taught us about the test itself.** Three of the twelve reports are not failures at all (an announcement, a
planning note, a checklist). In two cases the lookup offered the linked report and the agent declined it; in one of
them it was right to, because the link is the same warning seen in another library and not a cause. The benchmark's
pairs are links between issues. A link is not always a cause, which also limits how the 42% above should be read.

**Weaknesses.** The sessions ran inside the builder's own coding tool, with the project's notes visible to them. The
same model family helped build the product. A session's count of its own tool calls is its own word.

**The test agent.** `test_agent.py` is the stricter harness written afterwards: one file that gives the model its
tools and enforces the limits itself. A call past the limit is refused, the reporting project can neither be seen nor
opened, a rate-limit refusal is waited out, and every call and token is recorded. It has been run on one case so far.
`agent_pilot/` holds the two rule sheets the pilot's sessions were given and the twelve cases. The reports in
`cases.json` are short excerpts of public GitHub issues, quoted for this test; they belong to their authors.

```
pip install anthropic               # the only package the test agent needs; GitHub is read with GITHUB_TOKEN or `gh`
export ANTHROPIC_API_KEY=...        # spends real API credit: about 17 cents a session on Claude Fable 5.2
python test_agent.py run --cases agent_pilot/cases.json --out out --only case08 --max-usd 1
python test_agent.py score --cases agent_pilot/cases.json --out out
```


## The agent experiment (17 December 2026): a small gain, run twice

The pilot above was too small and three of its twelve cases were not failures. This is the same question on cases
that are: does asking Diastella's known-bugs lookup make a coding agent right more often?

**What was run.** From the 297 fair pairs, 158 show a failure by a written pattern. Sixty were drawn by a fixed seed,
at most four for one library, the pilot's twelve left out. Each report was then read once, without its answer, and
eight that were not failures were left out (the reasons are in the record), leaving 52 cases in 19 libraries. Each
case was given to two sessions of the test agent in this repository (`test_agent.py`, Claude Sonnet 5.5): one with
GitHub search only, one with GitHub search and the lookup. The agent enforces its own limits: 12 tool calls, and the
project that reported the failure is never shown. An answer is right only if it names the linked report. The rules
and the bar were written before any case was read (`agent_gain.py`). Then the whole thing was run a second time, under
rules written before the repeat started.

| | First run | Repeat | Both runs |
|---|---|---|---|
| GitHub search only | 7 of 52 | 6 of 52 | 13 of 104 sessions |
| GitHub search and Diastella's lookup | 12 of 52 | 9 of 52 | 21 of 104 sessions |
| Difference, with its 95% interval by library | 9.6 points (1.9 to 19.0) | 5.8 points (-3.6 to 16.0) | 7.7 points (0.9 to 15.6) |

**How to read it.** The bar set beforehand was that the interval, with whole libraries as the unit, excludes zero.
The first run met it. The repeat alone did not, so by its own rule the gain was not repeated. Both runs together meet
it, narrowly. The direction was the same both times, and the size is small. Of the seven cases right only with the
lookup in the first run, three were so again; in the other four the agent was wrong in both arms the second time. A
sign test on the nine cases that differed in the first run gives p = 0.18.

**What it does not show.** One model. Libraries the benchmark already covered, which have been looked at before. The
pairs are links between issues, not always causes, even after the reading. The lookup is the live service, whose
stored reports change from day to day. Nothing here says an agent finishes real work sooner.

**What else the records show.** In about twenty cases of each run the lookup returned the linked report, and the agent
gave it as its answer in five to eight of them. Four sessions in the first run tried to open the reporting project's
own issue and were refused. In the repeat, each of the two processes stopped once on a network timeout and was started
again; only unfinished sessions were run.

**Why the agent did not give the right report, and one sentence tried against it.** A reading of both runs
(`results/agent-gain-turned-down-2026-12-17.json`; counts by a script, reasons from the sessions' own notes; not a
test): in 41 sessions the lookup's answer held the linked report, and 13 gave it. Of the 28 that did not, 20 never
opened it (10 although it stood first), and 8 named another report of the same library. So one sentence was added to
the lookup's description ("Open the first one or two reports it returns ... before you rule them out: a title often
does not show whether a report explains a failure") and tested as a third arm on 46 NEW cases, because the sentence
had been chosen after reading the first 52. Each new case was run with the lookup as before and with the sentence,
twice over.

| | First run | Repeat | Both runs |
|---|---|---|---|
| The lookup as before | 10 of 46 | 10 of 46 | 20 of 92 sessions |
| With the added sentence | 12 of 46 | 9 of 46 | 21 of 92 sessions |
| Difference, with its 95% interval by library | 4.3 points (0.0 to 9.8) | -2.2 points (-6.7 to 0.0) | 1.1 points (-2.3 to 4.6) |

Not established, and the product's tool was not changed. The sentence did what it says: a returned linked report was
opened in 22 of 28 sessions against 16 of 26, and given in 13 against 8. Right answers did not rise with it. The
rules for the third arm and its repeat are rules 13 to 21 of `agent_gain.py`; its cases are
`agent_gain/cases_open.json` (48 drawn) and `cases_open_read.json` (46 kept), its sessions `agent_gain/results_open/`
and `results_open_repeat/`. It cost 5.75 dollars.

**The files.** `agent_gain.py` (the rules, how the cases were drawn, the scoring); `agent_gain/cases.json` (the sixty
drawn) and `agent_gain/cases_read.json` (the 52 kept); `agent_gain/results/` and `agent_gain/results_repeat/` (every
session: each call, each result shortened to 1,500 characters, tokens and cost); `results/agent-gain-2026-12-17.json`
(the record, with the reading of each case). The two runs of the first two arms cost 6.18 dollars of API credit. To run it yourself:
`uv run python test_agent.py run --cases agent_gain/cases_read.json --out my-results --model claude-sonnet-5-5`.

## How it was made

Diastella is built by one founder with the help of an AI coding assistant (Claude, through Claude Code), which wrote
much of this code under his direction. The measurements were designed to be checkable for that reason.

## Licence

Apache-2.0. See `LICENSE`.

Questions and corrections: open an issue, or write to hello@diastella.com.
