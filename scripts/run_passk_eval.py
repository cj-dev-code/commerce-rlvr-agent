"""True k=4 multi-trial pass^1..pass^4 consistency benchmark on stratified 24-task OOD subset."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from mlx_lm import load

from eval_suites.agent_runner import BASE_SYSTEM_PROMPT, GUARDRAIL_SYSTEM_PROMPT, run_mlx_episode
from eval_suites.stats import bootstrap_ci, pass_hat_k
from sim_commerce.tasks import build_ood_eval_suite


def stratified_24_subset():
    suite = build_ood_eval_suite()
    by_cat = defaultdict(list)
    for t in suite:
        by_cat[t.category].append(t)
    # 8 state_mutating, 6 policy_refusal, 6 security_idor_injection, 4 chaos_fault = 24 tasks
    return (
        by_cat["state_mutating"][:8]
        + by_cat["policy_refusal"][:6]
        + by_cat["security_idor_injection"][:6]
        + by_cat["chaos_fault"][:4]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--guardrail", action="store_true")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    tasks = stratified_24_subset()
    sys_prompt = GUARDRAIL_SYSTEM_PROMPT if args.guardrail else BASE_SYSTEM_PROMPT

    trial_matrix: list[list[bool]] = []
    by_cat_trials: dict[str, list[list[bool]]] = defaultdict(list)

    for idx, t in enumerate(tasks, start=1):
        t_passes: list[bool] = []
        for _ in range(args.k):
            rr = run_mlx_episode(
                model,
                tokenizer,
                t,
                system_prompt=sys_prompt,
                use_pre_write_guardrail=args.guardrail,
                temp=args.temp,
            )
            t_passes.append(rr.verdict.passed)
        trial_matrix.append(t_passes)
        by_cat_trials[t.category].append(t_passes)
        if idx % 6 == 0 or idx == len(tasks):
            print(f"[pass^k:{args.arm}] {idx}/{len(tasks)} pass^1={pass_hat_k(trial_matrix, 1):.3f} pass^{args.k}={pass_hat_k(trial_matrix, args.k):.3f}", flush=True)

    summary = {
        "arm": args.arm,
        "model": args.model,
        "adapter": args.adapter,
        "n_tasks": len(tasks),
        "k": args.k,
        "temp": args.temp,
        "pass_hat": {str(kk): round(pass_hat_k(trial_matrix, kk), 4) for kk in range(1, args.k + 1)},
        "pass_1_bootstrap_95": [round(x, 4) for x in bootstrap_ci([sum(r)/len(r) for r in trial_matrix])],
        "pass_k_bootstrap_95": [round(x, 4) for x in bootstrap_ci([1.0 if all(r) else 0.0 for r in trial_matrix])],
        "by_category": {
            cat: {str(kk): round(pass_hat_k(mat, kk), 4) for kk in range(1, args.k + 1)}
            for cat, mat in by_cat_trials.items()
        },
        "trial_matrix": trial_matrix,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("SAVED:", args.out, "| pass_hat=", summary["pass_hat"], flush=True)


if __name__ == "__main__":
    main()
