"""
Generate plans for 3 benchmark tasks using locally-served open-source models
via vLLM's OpenAI-compatible API endpoint.

Usage:
    python inference_vllm_eval.py --base-url http://localhost:8000/v1 --model-name Qwen/Qwen3-32B --output-tag qwen3-32b
"""

import argparse
import json
import time
from pathlib import Path
from openai import OpenAI

SHOWCASE_PATH = Path(__file__).parent / "logs" / "inference_showcase_top3.json"
OUTPUT_DIR = Path(__file__).parent / "logs"

SYSTEM_PROMPT = (
    "You are a helpful biomedical assistant assigned with the task of problem-solving.\n"
    "To achieve this, you will be using an interactive coding environment equipped with "
    "a variety of tool functions, data, and softwares to assist you throughout the process.\n\n"
    "Given a task, make a plan first. The plan should be a numbered list of steps that you "
    "will take to solve the task. Be specific and detailed.\n"
    "Format your plan as a checklist with empty checkboxes like this:\n"
    "1. [ ] First step\n"
    "2. [ ] Second step\n"
    "3. [ ] Third step"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True, help="vLLM OpenAI-compatible base URL")
    parser.add_argument("--model-name", required=True, help="Model name as served by vLLM")
    parser.add_argument("--output-tag", required=True, help="Tag for output filename")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true", help="Disable thinking for Qwen3 models")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="dummy")

    with open(SHOWCASE_PATH) as f:
        tasks = json.load(f)

    print(f"\nModel: {args.model_name}")
    print(f"Endpoint: {args.base_url}")
    print(f"{'='*60}")

    results = []
    for task in tasks:
        idx = task["test_index"]
        print(f"  Task {task['rank']} (test idx {idx})... ", end="", flush=True)

        t0 = time.time()
        kwargs = dict(
            model=args.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task["input"]},
            ],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        if args.no_thinking:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        resp = client.chat.completions.create(**kwargs)
        generated = resp.choices[0].message.content
        elapsed = time.time() - t0

        results.append({
            "rank": task["rank"],
            "test_index": idx,
            "input": task["input"],
            "generated": generated,
            "ground_truth": task["ground_truth"],
            "elapsed_sec": round(elapsed, 1),
        })
        print(f"done ({elapsed:.1f}s)")

    out_path = OUTPUT_DIR / f"inference_showcase_top3_{args.output_tag}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
