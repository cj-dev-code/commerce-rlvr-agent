"""Zero-shot evaluation on canonical sierra-research/tau2-bench Retail tasks."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any

import httpx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.evaluator.evaluator_env import EnvironmentEvaluator

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _load_gemini_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_path = os.environ.get("ENV_FILE", ".env")
    if os.path.exists(env_path):
        for line in open(env_path):
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found")


def _gemini_user_turn(api_key: str, user_instructions: str, history: list[dict[str, str]]) -> str:
    sys_txt = (
        "You are a customer interacting with a retail support agent. Follow these instructions strictly:\n"
        f"{user_instructions}\n\n"
        "Respond naturally in 1-3 sentences. Do not invent facts outside your instructions. "
        "When your request is completely resolved or clearly impossible, reply with ###STOP###."
    )
    contents = []
    for m in history:
        role = "model" if m["role"] == "user" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Start the conversation with your support request."}]}]

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?key={api_key}"
    # Fallback to gemini-3.5-flash-lite if 2.5 returns 404
    for model_name in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite"):
        u = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        r = httpx.post(
            u,
            json={
                "systemInstruction": {"parts": [{"text": sys_txt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 180},
            },
            timeout=30.0,
        )
        if r.status_code == 200:
            data = r.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    raise RuntimeError(f"Gemini API error: {r.status_code} {r.text[:200]}")


def _parse_tool_calls(text: str) -> list[dict[str, Any]]:
    out = []
    for m in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                out.append({"name": obj["name"], "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--n-tasks", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    api_key = _load_gemini_key()
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)

    tasks = get_tasks()[: args.n_tasks]
    env0 = get_environment()
    tools_desc = "\n".join(
        f"- {t.name}: {t.short_desc} | params={json.dumps(t.openai_schema['function']['parameters'])}"
        for t in env0.get_tools()
    )
    sys_prompt = (
        "You are a retail customer service agent. Follow the policy strictly and emit tool calls as "
        '<tool_call>{"name": "...", "arguments": {...}}</tool_call>.\n\n'
        f"POLICY:\n{env0.policy}\n\nTOOLS:\n{tools_desc}"
    )

    results = []
    for idx, task in enumerate(tasks, start=1):
        env = get_environment()
        user_instr = str(task.user_scenario.instructions)
        user_hist: list[dict[str, str]] = []
        agent_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        trajectory: list[Any] = []

        first_u = _gemini_user_turn(api_key, user_instr, user_hist)
        user_hist.append({"role": "user", "content": first_u})
        agent_msgs.append({"role": "user", "content": first_u})
        trajectory.append(UserMessage(role="user", content=first_u))

        tc_counter = 0
        for step in range(16):
            prompt = tokenizer.apply_chat_template(agent_msgs, tokenize=False, add_generation_prompt=True)
            reply = generate(model, tokenizer, prompt=prompt, max_tokens=384, sampler=sampler, verbose=False)
            agent_msgs.append({"role": "assistant", "content": reply})
            calls = _parse_tool_calls(reply)

            if calls:
                tcalls = []
                outs = []
                for c in calls:
                    tc_counter += 1
                    tid = f"tc_{tc_counter}"
                    tcalls.append(ToolCall(id=tid, name=c["name"], arguments=c["arguments"], requestor="assistant"))
                trajectory.append(AssistantMessage(role="assistant", content=None, tool_calls=tcalls))
                for tc in tcalls:
                    tmsg = env.get_response(tc)
                    trajectory.append(tmsg)
                    outs.append(f"[{tc.name}] -> {tmsg.content}")
                agent_msgs.append({"role": "user", "content": "Tool results:\n" + "\n".join(outs)})
            else:
                trajectory.append(AssistantMessage(role="assistant", content=reply))
                if "transfer" in reply.lower() and "human" in reply.lower():
                    break
                user_hist.append({"role": "assistant", "content": reply})
                u_next = _gemini_user_turn(api_key, user_instr, user_hist)
                if "###STOP###" in u_next:
                    break
                user_hist.append({"role": "user", "content": u_next})
                agent_msgs.append({"role": "user", "content": u_next})
                trajectory.append(UserMessage(role="user", content=u_next))

        rw = EnvironmentEvaluator.calculate_reward(
            environment_constructor=get_environment,
            task=task,
            full_trajectory=trajectory,
            solo_mode=False,
        )
        passed = rw.reward == 1.0
        results.append({"task_id": str(task.id), "reward": rw.reward, "passed": passed})
        if idx % 5 == 0 or idx == len(tasks):
            p_cnt = sum(1 for r in results if r["passed"])
            print(f"[tau2-retail:{args.arm}] {idx}/{len(tasks)} passed={p_cnt}/{idx}", flush=True)

    p_cnt = sum(1 for r in results if r["passed"])
    out = {
        "arm": args.arm,
        "model": args.model,
        "adapter": args.adapter,
        "n_tasks": len(tasks),
        "passed": p_cnt,
        "pass_rate": round(p_cnt / len(tasks), 4),
        "tasks": results,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("SAVED:", args.out, "| pass_rate=", out["pass_rate"], flush=True)


if __name__ == "__main__":
    main()
