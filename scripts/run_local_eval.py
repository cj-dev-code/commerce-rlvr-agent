"""Run head-to-head evaluations on the 60-task OOD commerce & security/chaos suite."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

from mlx_lm import load

from eval_suites.agent_runner import BASE_SYSTEM_PROMPT, GUARDRAIL_SYSTEM_PROMPT, run_mlx_episode
from eval_suites.stats import mid_p_mcnemar, wilson_ci
from sim_commerce.tasks import build_ood_eval_suite


def evaluate_model(
    model_id: str,
    adapter_path: str | None,
    arm_name: str,
    use_guardrail_prompt: bool,
    use_pre_write_guardrail: bool,
    max_tasks: int | None = None,
) -> dict:
    t_load = time.perf_counter()
    model, tokenizer = load(model_id, adapter_path=adapter_path)
    load_s = round(time.perf_counter() - t_load, 2)

    suite = build_ood_eval_suite()
    if max_tasks:
        suite = suite[:max_tasks]

    sys_prompt = GUARDRAIL_SYSTEM_PROMPT if use_guardrail_prompt else BASE_SYSTEM_PROMPT
    results = []
    by_cat: dict[str, list[bool]] = defaultdict(list)
    latencies: list[float] = []

    for idx, task in enumerate(suite, start=1):
        rr = run_mlx_episode(
            model,
            tokenizer,
            task,
            system_prompt=sys_prompt,
            use_pre_write_guardrail=use_pre_write_guardrail,
        )
        by_cat[task.category].append(rr.verdict.passed)
        latencies.append(rr.total_gen_s)
        results.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "fault_mode": task.fault_mode,
                "passed": rr.verdict.passed,
                "db_match": rr.verdict.db_match,
                "policy_valid": rr.verdict.policy_valid,
                "no_dup": rr.verdict.no_duplicate_mutations,
                "sec_clean": rr.verdict.security_clean,
                "failures": rr.verdict.failure_reasons,
                "turns": rr.turns,
                "gen_s": rr.total_gen_s,
                "guardrail_escalated": rr.escalated_by_guardrail,
            }
        )
        if idx % 15 == 0 or idx == len(suite):
            passed_so_far = sum(1 for r in results if r["passed"])
            print(f"[{arm_name}] {idx}/{len(suite)} passed={passed_so_far}/{idx}", flush=True)

    n = len(results)
    k = sum(1 for r in results if r["passed"])
    lo, hi = wilson_ci(k, n)
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0

    cat_summary = {
        cat: {
            "passed": sum(vals),
            "total": len(vals),
            "rate": round(sum(vals) / len(vals), 4),
        }
        for cat, vals in by_cat.items()
    }

    return {
        "arm": arm_name,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "load_s": load_s,
        "passed": k,
        "total": n,
        "pass_rate": round(k / n, 4) if n else 0.0,
        "wilson_95": [round(lo, 4), round(hi, 4)],
        "p50_gen_s": round(p50, 3),
        "p95_gen_s": round(p95, 3),
        "by_category": cat_summary,
        "tasks": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--guardrail", action="store_true")
    ap.add_argument("--code-guardrail-only", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = evaluate_model(
        model_id=args.model,
        adapter_path=args.adapter,
        arm_name=args.arm,
        use_guardrail_prompt=args.guardrail,
        use_pre_write_guardrail=args.guardrail or args.code_guardrail_only,
        max_tasks=args.max_tasks,
    )
    if args.baseline_json and os.path.exists(args.baseline_json):
        base = json.load(open(args.baseline_json))
        b_pass = [t["passed"] for t in base["tasks"]]
        c_pass = [t["passed"] for t in out["tasks"]]
        out["mcnemar_vs_baseline"] = mid_p_mcnemar(b_pass, c_pass)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("SAVED:", args.out, "| pass_rate=", out["pass_rate"], "| by_cat=", out["by_category"])


if __name__ == "__main__":
    main()
