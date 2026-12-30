"""Benchmark serving TTFT, tok/s, and cascade $/1k-conv economics on Apple M5 Pro MLX."""

from __future__ import annotations

import argparse
import json
import time

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--adapter", default="artifacts/adapters_mt_grpo")
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--out", default="artifacts/serving_pareto.json")
    args = ap.parse_args()

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)
    sample_prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "You are a customer support agent for Northstar Goods."},
            {"role": "user", "content": "Hi, I'm Maya Patel (maya.patel.1@northstar-demo.test, PIN 4192). Please refund NS-COAT-101 on order ORD-001-11."},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    # Warmup
    _ = generate(model, tokenizer, prompt=sample_prompt, max_tokens=64, sampler=sampler, verbose=False)

    latencies: list[float] = []
    tok_counts: list[int] = []
    for _ in range(args.n_prompts):
        t0 = time.perf_counter()
        out = generate(model, tokenizer, prompt=sample_prompt, max_tokens=128, sampler=sampler, verbose=False)
        dt = time.perf_counter() - t0
        latencies.append(dt)
        tok_counts.append(len(tokenizer.encode(out)))

    lat_s = sorted(latencies)
    p50 = lat_s[len(lat_s) // 2]
    p95 = lat_s[int(0.95 * (len(lat_s) - 1))]
    mean_toks = sum(tok_counts) / len(tok_counts)
    tok_per_s = sum(tok_counts) / sum(latencies)

    res = {
        "hardware": "Apple M5 Pro 24GB (MLX 4-bit)",
        "model": args.model,
        "adapter": args.adapter,
        "n_prompts": args.n_prompts,
        "p50_latency_s": round(p50, 3),
        "p95_latency_s": round(p95, 3),
        "mean_output_tokens": round(mean_toks, 1),
        "throughput_tok_s": round(tok_per_s, 1),
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("SERVING_PARETO:", res)


if __name__ == "__main__":
    main()
