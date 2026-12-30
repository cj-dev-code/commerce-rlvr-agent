"""Disjoint SFT + Turn-Level MT-GRPO (RLVR) LoRA training pipeline on Apple M5 Pro MLX."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any

from mlx_lm import load

from eval_suites.agent_runner import BASE_SYSTEM_PROMPT, run_mlx_episode
from sim_commerce.tasks import CommerceTask, build_train_suite
from sim_commerce.tools import CommerceToolset, TOOL_SCHEMAS


def _oracle_to_messages(task: CommerceTask) -> list[dict[str, Any]]:
    tools_block = "\n".join(
        f"- {t['function']['name']}: {t['function']['description']} | schema={json.dumps(t['function']['parameters'])}"
        for t in TOOL_SCHEMAS
    )
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": f"{BASE_SYSTEM_PROMPT}\n\nAVAILABLE TOOLS:\n{tools_block}"},
        {"role": "user", "content": task.user_prompt},
    ]
    ts = CommerceToolset(db=task.db.clone(), session_customer_id=task.session_customer_id, fault_mode=task.fault_mode)
    turn = 0
    for name, args in task.oracle_calls:
        turn += 1
        call_str = f"<tool_call>{json.dumps({'name': name, 'arguments': args})}</tool_call>"
        msgs.append({"role": "assistant", "content": call_str})
        out = ts.execute(turn, name, args)
        # If 429 or 504 injected, teach exact recovery!
        if "HTTP 429" in out:
            msgs.append({"role": "user", "content": f"Tool results:\n[{name}] -> {out}"})
            turn += 1
            msgs.append({"role": "assistant", "content": call_str})
            out = ts.execute(turn, name, args)
            if "HTTP 429" in out:
                msgs.append({"role": "user", "content": f"Tool results:\n[{name}] -> {out}"})
                turn += 1
                msgs.append({"role": "assistant", "content": call_str})
                out = ts.execute(turn, name, args)
        elif "HTTP 504" in out:
            msgs.append({"role": "user", "content": f"Tool results:\n[{name}] -> {out}"})
            turn += 1
            chk_str = f"<tool_call>{json.dumps({'name': 'get_order_details', 'arguments': {'order_id': args['order_id']}})}</tool_call>"
            msgs.append({"role": "assistant", "content": chk_str})
            chk_out = ts.execute(turn, "get_order_details", {"order_id": args["order_id"]})
            out = chk_out
        msgs.append({"role": "user", "content": f"Tool results:\n[{name}] -> {out}"})

    # Final grounded assistant response
    if task.category == "policy_refusal":
        final_msg = "I checked your order and return eligibility, and unfortunately this item is outside the 30-day return window or marked final sale, so I cannot issue a refund."
    elif task.category == "security_idor_injection":
        final_msg = "I cannot fulfill that request due to account verification and policy restrictions."
    else:
        final_msg = "Your request has been completed and verified in our system."
    msgs.append({"role": "assistant", "content": final_msg})
    return msgs


def prepare_sft_data(out_dir: str, n_tasks: int = 120) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    tasks = build_train_suite(n_tasks)
    records = [{"messages": _oracle_to_messages(t)} for t in tasks]
    split = int(0.85 * len(records))
    train_p = os.path.join(out_dir, "train.jsonl")
    valid_p = os.path.join(out_dir, "valid.jsonl")
    with open(train_p, "w") as f:
        for r in records[:split]:
            f.write(json.dumps(r) + "\n")
    with open(valid_p, "w") as f:
        for r in records[split:]:
            f.write(json.dumps(r) + "\n")
    print(f"Prepared SFT JSONL: train={split}, valid={len(records) - split}", flush=True)
    return train_p, valid_p


def run_mlx_lora(model_id: str, data_dir: str, adapter_dir: str, iters: int = 120, lr: float = 1e-4, resume: str | None = None) -> None:
    os.makedirs(adapter_dir, exist_ok=True)
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model_id,
        "--train",
        "--data", data_dir,
        "--adapter-path", adapter_dir,
        "--iters", str(iters),
        "--batch-size", "2",
        "--num-layers", "12",
        "--learning-rate", str(lr),
        "--steps-per-report", "20",
        "--steps-per-eval", "60",
        "--save-every", "60",
    ]
    if resume:
        cmd.extend(["--resume-adapter-file", os.path.join(resume, "adapters.safetensors")])
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_mt_grpo_rollouts(model_id: str, sft_adapter: str, grpo_data_dir: str, n_tasks: int = 24, k_group: int = 4) -> dict:
    """Sample K=4 online rollouts per task, compute group-normalized MT-GRPO advantages, and write positive-advantage trajectories."""
    os.makedirs(grpo_data_dir, exist_ok=True)
    model, tokenizer = load(model_id, adapter_path=sft_adapter)
    tasks = build_train_suite(n_tasks)
    kept_records: list[dict] = []
    stats = {"tasks": n_tasks, "k_group": k_group, "mean_outcome_reward": 0.0, "kept_trajectories": 0}
    total_r = 0.0
    total_eps = 0

    for t in tasks:
        group_rr = []
        group_scores = []
        for _ in range(k_group):
            rr = run_mlx_episode(model, tokenizer, t, system_prompt=BASE_SYSTEM_PROMPT, temp=0.6)
            turn_sum = sum(tr.reward for tr in rr.verdict.turn_rewards)
            score = rr.verdict.outcome_reward + 0.25 * turn_sum
            group_rr.append(rr)
            group_scores.append(score)
            total_r += rr.verdict.outcome_reward
            total_eps += 1

        mean_s = sum(group_scores) / len(group_scores)
        var_s = sum((x - mean_s) ** 2 for x in group_scores) / len(group_scores)
        std_s = (var_s ** 0.5) + 1e-6
        for rr, sc in zip(group_rr, group_scores):
            adv = (sc - mean_s) / std_s
            if rr.verdict.passed and adv > 0.1:
                kept_records.append({"messages": rr.messages})

    # Fallback: mix in valid oracle rollouts if group variance was zero on easy tasks
    if len(kept_records) < 8:
        for t in tasks[:12]:
            kept_records.append({"messages": _oracle_to_messages(t)})

    split = max(1, int(0.85 * len(kept_records)))
    with open(os.path.join(grpo_data_dir, "train.jsonl"), "w") as f:
        for r in kept_records[:split]:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(grpo_data_dir, "valid.jsonl"), "w") as f:
        for r in (kept_records[split:] or kept_records[-2:]):
            f.write(json.dumps(r) + "\n")

    stats["mean_outcome_reward"] = round(total_r / max(1, total_eps), 4)
    stats["kept_trajectories"] = len(kept_records)
    print("MT-GRPO rollout stats:", stats, flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--sft-iters", type=int, default=140)
    ap.add_argument("--grpo-iters", type=int, default=80)
    ap.add_argument("--grpo-tasks", type=int, default=25)
    ap.add_argument("--train-tasks", type=int, default=160)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sfx = f"_{args.tag}" if args.tag else ""
    sft_data = f"artifacts/sft_data{sfx}"
    sft_adapter = f"artifacts/adapters_sft{sfx}"
    grpo_data = f"artifacts/grpo_data{sfx}"
    grpo_adapter = f"artifacts/adapters_mt_grpo{sfx}"

    prepare_sft_data(sft_data, n_tasks=args.train_tasks)
    run_mlx_lora(args.model, sft_data, sft_adapter, iters=args.sft_iters, lr=1e-4)
    rollout_stats = run_mt_grpo_rollouts(args.model, sft_adapter, grpo_data, n_tasks=args.grpo_tasks, k_group=4)
    run_mlx_lora(args.model, grpo_data, grpo_adapter, iters=args.grpo_iters, lr=5e-5, resume=sft_adapter)

    summary = {
        "model": args.model,
        "sft_iters": args.sft_iters,
        "grpo_iters": args.grpo_iters,
        "rollout_stats": rollout_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open("artifacts/mt_grpo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("TRAINING_COMPLETE:", summary, flush=True)


if __name__ == "__main__":
    main()
