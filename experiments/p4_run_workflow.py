"""P4 — execute one workflow variant on MATH train (119, datasets/math_validate.jsonl) and/or
test (486, datasets/math_test.jsonl) with gpt-4o-mini at temperature 0. USES THE OPENAI API.

* DiverseFlow modules are imported unmodified; the key is never written anywhere:
  LLMConfig(key=None) lets the OpenAI SDK read OPENAI_API_KEY from the environment.
* Scoring = the authors' MATHBenchmark.evaluate_problem (LLM answer extraction + rule check +
  LLM judge on mismatch, all gpt-4o-mini, temperature 0). A rule-only score on the raw output
  is recorded too.
* Each query gets its own Workflow instance, so its cost is exact (the shipped costs are
  differences of a tracker shared by 50 concurrent queries).
* Resumable: finished (split, idx) rows are skipped. Spend -> results/api_spend.csv.

Usage:
  python experiments/p4_run_workflow.py --variant w2_base --run r1 [--split all|train|test] [--limit N]
Output: results/p4/exec/<variant>__<run>.jsonl  (compact per-query records)
        experiments/_cache/p4_raw/<variant>__<run>.jsonl  (full outputs)
  --mock: no network; a fake OpenAI client returns canned responses so the whole plumbing
          (workflow, operators, scoring, cost tracking, output files) can be tested for $0.
          Mock outputs go to experiments/_cache/p4_mock/ and are never logged as spend.
"""
import argparse
import asyncio
import contextlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import EXP, MATH_TEST_JSONL, MATH_VAL_JSONL, REPO, RESULTS, ensure_dir  # noqa: E402
import api_spend  # noqa: E402

DF = os.path.join(REPO, "DiverseFlow")
EST_PER_QUERY = 0.0035   # USD; shipped W2 mean $0.0030 + scoring calls (extraction / judge), conservative


def load_rows(split):
    rows = []
    for sp, path, offset in (("train", MATH_VAL_JSONL, 0), ("test", MATH_TEST_JSONL, 119)):
        if split not in ("all", sp):
            continue
        with open(path) as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                rows.append(dict(split=sp, idx=i, query_idx=offset + i, problem=r["problem"], solution=r["solution"],
                                 type=r["type"]))
    return rows


class _FakeCompletions:
    """Canned gpt-4o-mini stand-in used only with --mock."""

    async def create(self, model, messages, **kw):
        import types
        p = messages[-1]["content"]
        if "solution_letter" in p:
            txt = "<thought>All agree.</thought>\n<solution_letter>A</solution_letter>"
        elif "Python programmer" in p:
            txt = "```python\ndef solve():\n    return 1\n```"
        elif "directly extract the final answer" in p:
            txt = "\\boxed{1}"
        elif "judge if the following answer is correct" in p:
            txt = "0"
        else:
            txt = "Step 1: think. The answer is \\boxed{1}."
        usage = types.SimpleNamespace(prompt_tokens=len(p) // 4, completion_tokens=len(txt) // 4)
        msg = types.SimpleNamespace(content=txt)
        return types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(message=msg)])


class _FakeClient:
    def __init__(self, *a, **k):
        import types
        self.chat = types.SimpleNamespace(completions=_FakeCompletions())


def load_workflow_class(variant):
    path = os.path.join(EXP, "workflows", variant, "graph.py")
    spec = importlib.util.spec_from_file_location(f"wf_{variant}_graph", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Workflow


async def main_async(a):
    work = ensure_dir(os.path.join(EXP, "_cache", "p4_work", f"{a.variant}__{a.run}"))
    os.chdir(work)                                  # DiverseFlow logger + Programmer code run here
    sys.path.insert(0, DF)
    from openai import AsyncOpenAI
    from scripts.async_llm import LLMConfig, create_llm_instance
    from benchmarks.math import MATHBenchmark

    if a.mock:
        os.environ.setdefault("OPENAI_API_KEY", "mock-not-a-key")
    elif not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    cfg = LLMConfig({"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "key": None, "base_url": None})
    shared = _FakeClient() if a.mock else AsyncOpenAI(max_retries=6)
    Workflow = load_workflow_class(a.variant)

    res_dir = os.path.join(EXP, "_cache", "p4_mock") if a.mock else os.path.join(RESULTS, "p4", "exec")
    out_compact = os.path.join(ensure_dir(res_dir), f"{a.variant}__{a.run}.jsonl")
    out_raw = os.path.join(ensure_dir(os.path.join(EXP, "_cache", "p4_mock" if a.mock else "p4_raw")), f"{a.variant}__{a.run}.raw.jsonl")
    done = set()
    if os.path.exists(out_compact):
        with open(out_compact) as f:
            done = {(r["split"], r["idx"]) for r in map(json.loads, f)}
    rows = [r for r in load_rows(a.split) if (r["split"], r["idx"]) not in done]
    if a.limit:
        rows = rows[: a.limit]
    if not rows:
        print("nothing to do")
        return
    if not a.mock:
        api_spend.check_budget(len(rows) * EST_PER_QUERY, f"{a.variant}/{a.run}: {len(rows)} queries")

    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    tot = dict(wf_in=0, wf_out=0, sc_in=0, sc_out=0, cost=0.0, n=0)
    fc = open(out_compact, "a")
    fr = open(out_raw, "a")

    async def one(r):
        async with sem:
            wf = Workflow(name="MATH", llm_config=cfg, dataset="MATH")
            wf.llm.aclient = shared
            bench = MATHBenchmark("MATH", "unused", os.path.join(work, "mismatch_logs"), llm_config=cfg)
            bench._extraction_llm = create_llm_instance(cfg)
            bench._extraction_llm.aclient = shared
            t0 = time.time()
            q, output, expected, score, ret_cost = await bench.evaluate_problem(
                {"problem": r["problem"], "solution": r["solution"]}, wf)
            dt = time.time() - t0
            ut, st = wf.llm.usage_tracker, bench._extraction_llm.usage_tracker
            rule_score, rule_ans = bench.calculate_score(r["solution"], str(output))
            with contextlib.suppress(Exception):
                wf.programmer.process_pool.shutdown(wait=False, cancel_futures=True)
            rec = dict(variant=a.variant, run=a.run, split=r["split"], idx=r["idx"], query_idx=r["query_idx"],
                       type=r["type"], score=float(score), rule_score=int(rule_score),
                       wf_cost=ut.total_cost, scoring_cost=st.total_cost, n_calls=len(ut.usage_history),
                       in_tokens=ut.total_input_tokens, out_tokens=ut.total_output_tokens,
                       error=bool(ret_cost == 0.0), latency_s=round(dt, 2), prediction_tail=str(output)[-300:])
            async with lock:
                fc.write(json.dumps(rec) + "\n")
                fc.flush()
                fr.write(json.dumps(dict(rec, prediction=str(output), rule_answer=rule_ans)) + "\n")
                fr.flush()
                tot["wf_in"] += ut.total_input_tokens
                tot["wf_out"] += ut.total_output_tokens
                tot["sc_in"] += st.total_input_tokens
                tot["sc_out"] += st.total_output_tokens
                tot["cost"] += ut.total_cost + st.total_cost
                tot["n"] += 1
                if tot["n"] % 25 == 0:
                    print(f"[{a.variant}/{a.run}] {tot['n']}/{len(rows)} done, ${tot['cost']:.3f}", file=sys.stderr, flush=True)

    t0 = time.time()
    log_path = os.path.join(work, "stdout.log")
    try:
        with open(log_path, "a") as lf, contextlib.redirect_stdout(lf):
            await asyncio.gather(*(one(r) for r in rows))
    finally:
        fc.close()
        fr.close()
        cost_wf = api_spend.price("gpt-4o-mini", tot["wf_in"], tot["wf_out"])
        cost_sc = api_spend.price("gpt-4o-mini", tot["sc_in"], tot["sc_out"])
        if a.mock:
            print(f"[mock] {tot['n']} queries, simulated cost ${cost_wf + cost_sc:.4f} (not logged)", file=sys.stderr)
            return
        api_spend.log("P4", f"{a.variant}/{a.run} workflow calls", "gpt-4o-mini", tot["n"], tot["wf_in"], tot["wf_out"], cost_wf,
                      note=f"split={a.split}")
        api_spend.log("P4", f"{a.variant}/{a.run} scoring (extract+judge)", "gpt-4o-mini", tot["n"], tot["sc_in"], tot["sc_out"],
                      cost_sc, note=f"split={a.split}")
        print(f"[{a.variant}/{a.run}] finished {tot['n']} queries in {time.time()-t0:.0f}s, "
              f"cost ${cost_wf + cost_sc:.3f} (total spent ${api_spend.spent():.2f})", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--run", default="r1")
    ap.add_argument("--split", default="all", choices=["all", "train", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--mock", action="store_true", help="fake client, no network, no spend (plumbing test)")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
