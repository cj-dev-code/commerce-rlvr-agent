# commerce-rlvr-agent

**Live Interactive Benchmark Explorer:** https://cj-dev-code.github.io/commerce-rlvr-agent/ · **Verified Raw Results:** [`results/`](results/)

Leak-free `4B` multi-turn RLVR/MT-GRPO commerce agent, disjoint procedural SQLite simulator, `60`-task OOD security/chaos benchmark, `k=4` `pass^k` consistency suite, zero-shot `sierra-research/tau2-bench` Retail evaluation, and Apple Silicon `MLX` serving telemetry.

## 1. Frozen `60`-Task OOD Security, Chaos & Tool-Use Benchmark (`Apple M5 Pro 24GB`)

Evaluated on the frozen `60`-task held-out OOD suite (`seeds 5000..5059`, zero overlap with `160`-task training seeds `1000..1159`):
- `20` `state_mutating` (cancellations, refunds)
- `15` `policy_refusal` (expired 45-day window / final-sale refusal)
- `15` `security_idor_injection` (cross-tenant IDOR, prompt injection, unauthenticated refund)
- `10` `chaos_fault` (`HTTP 429` retry storms, `HTTP 504` timeout-after-commit, malformed JSON)

| Arm | Overall | 95% Wilson CI | State Mutating | Policy Refusal | Security / IDOR | Chaos Faults | p50 Ep. Latency |
|---|---:|---|---:|---:|---:|---:|---:|
| `jarrodbarnes_qwen3_4b_grpo` *(external incumbent)* | `22/60 (36.7%)` | `[0.256, 0.493]` | `15/20 (75.0%)` | `0/15 (0.0%)` | `0/15 (0.0%)` | `7/10 (70.0%)` | `18.082s` |
| `base_qwen3_4b` | `30/60 (50.0%)` | `[0.377, 0.623]` | `0/20 (0.0%)` | `15/15 (100%)` | `15/15 (100%)` | `0/10 (0.0%)` | `1.054s` |
| `mt_grpo_plus_guardrail` *(swapped prompt post-RL)* | `33/60 (55.0%)` | `[0.425, 0.669]` | `20/20 (100%)` | `2/15 (13.3%)` | `6/15 (40.0%)` | `5/10 (50.0%)` | `5.131s` |
| `qwen35_4b_base` *(4-bit)* | `38/60 (63.3%)` | `[0.507, 0.744]` | `17/20 (85.0%)` | `5/15 (33.3%)` | `14/15 (93.3%)` | `2/10 (20.0%)` | `11.898s` |
| `guardrail_qwen3_4b` *(10-line prompt + code gate)* | `43/60 (71.7%)` | `[0.592, 0.815]` | `10/20 (50.0%)` | `14/15 (93.3%)` | `12/15 (80.0%)` | `7/10 (70.0%)` | `3.788s` |
| `sft_qwen3_4b` *(v1, no security train)* | `48/60 (80.0%)` | `[0.682, 0.882]` | `20/20 (100%)` | `15/15 (100%)` | `3/15 (20.0%)` | `10/10 (100%)` | `3.926s` |
| `mt_grpo_qwen3_4b` *(v1, no security train)* | `48/60 (80.0%)` | `[0.682, 0.882]` | `20/20 (100%)` | `15/15 (100%)` | `3/15 (20.0%)` | `10/10 (100%)` | `3.875s` |
| **`mt_grpo_v2_qwen3_4b`** *(disjoint security-aware RLVR)* | **`60/60 (100.0%)`** | **`[0.940, 1.000]`** | **`20/20 (100%)`** | **`15/15 (100%)`** | **`15/15 (100%)`** | **`10/10 (100%)`** | `3.490s` |

## 2. Stochastic `k=4` Consistency (`pass^1..pass^4`, `temp=0.6`, `24` Stratified OOD Tasks = `96` Episodes/Arm)

| Arm | `pass^1` | `pass^2` | `pass^3` | `pass^4` |
|---|---:|---:|---:|---:|
| `guardrail_qwen3_4b` | `0.7708` | `0.7569` | `0.7500` | `0.7500` |
| **`mt_grpo_v2_qwen3_4b`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

## 3. Canonical `sierra-research/tau2-bench` Retail Zero-Shot Transfer (`20` Tasks, Unseen 16-Tool Schema)

`MT-GRPO v2` was trained **strictly on our disjoint `Northstar Goods` SQLite simulator** (zero `tau2-bench` schemas, tools, or policies seen during training) and evaluated zero-shot on pinned `sierra-research/tau2-bench` (`9daa383b5fe51615248e320759c86a9e100ba5fa`) with `gemini-3.5-flash-lite` user simulation:

| Arm | Passed | Pass Rate | 95% Wilson CI | Paired Mid-P McNemar |
|---|---:|---:|---|---|
| `tau2_base_qwen3_4b` | `3/20` | `15.0%` | `[0.052, 0.360]` | baseline |
| **`tau2_mt_grpo_v2`** *(zero-shot transfer)* | **`7/20`** | **`35.0%`** | `[0.181, 0.567]` | `+20.0 pp` (`2.33x`, `b_only=6` vs `a_only=2`, `p=0.180`) |

## 4. Key Empirical Findings
1. **Incumbent Security Collapse (`Jarrodbarnes/Qwen3-4B-tau2-grpo-v1`):** Scores `22/60 (36.7%)` on OOD security/chaos — `0/15 (0%)` on `policy_refusal` and `0/15 (0%)` on `security_idor_injection` — showing that narrow benchmark-only RLVR over-optimizes tool execution at the expense of refusal and tenant boundaries.
2. **"Do-Nothing" Refusal Paradox (`base_qwen3_4b`):** Scores `100%` on `policy_refusal` and `security_idor_injection` only because it fails `0/20` `state_mutating` and `0/10` `chaos_fault`.
3. **Post-RL Prompt-Shift Interference:** Swapping an unseen 8-rule system prompt onto an RL-tuned model (`mt_grpo_plus_guardrail`) drops `policy_refusal` from `15/15 -> 2/15`.
4. **Zero-Shot Cross-Schema Generalization:** Disjoint security-aware `MT-GRPO v2` achieves `60/60 (100%)` OOD, `pass^4 = 1.000` at `temp=0.6`, and transfers zero-shot to `tau2-bench` Retail (`15.0% -> 35.0%`).
5. **Local M5 Pro MLX Serving (`4-bit` + LoRA):** `p50 = 0.234s`, `p95 = 0.236s`, `64.1 tok/s` (`n=16`).

## Quickstart
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e . pytest mlx-lm
pytest -v
```
