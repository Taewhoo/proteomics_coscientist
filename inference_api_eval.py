"""
Generate plans for 3 benchmark tasks using GPT-5.2 and Claude Opus 4.6,
then save results alongside ground truth for comparison.
"""

import json
import yaml
import time
from pathlib import Path
from openai import OpenAI
from anthropic import Anthropic

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent / "config.yaml"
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

MODELS = {
    "gpt-5.2": {
        "provider": "openai",
        "model_id": "gpt-5.2",
    },
    "claude-opus-4.6": {
        "provider": "anthropic",
        "model_id": "claude-opus-4-6",
    },
}

# ── Load config and inputs ───────────────────────────────────────────────────
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)

with open(SHOWCASE_PATH) as f:
    tasks = json.load(f)

openai_client = OpenAI(api_key=cfg["openai"]["api_key"])
anthropic_client = Anthropic(api_key=cfg["anthropic"]["api_key"])


# ── Generation functions ─────────────────────────────────────────────────────
def generate_openai(model_id: str, system: str, user_msg: str) -> str:
    resp = openai_client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.6,
        max_completion_tokens=4096,
    )
    return resp.choices[0].message.content


def generate_anthropic(model_id: str, system: str, user_msg: str) -> str:
    resp = anthropic_client.messages.create(
        model=model_id,
        system=system,
        messages=[
            {"role": "user", "content": user_msg},
        ],
        temperature=0.6,
        max_tokens=4096,
    )
    return resp.content[0].text


GENERATORS = {
    "openai": generate_openai,
    "anthropic": generate_anthropic,
}


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    results = {}

    for model_name, model_cfg in MODELS.items():
        provider = model_cfg["provider"]
        model_id = model_cfg["model_id"]
        generate = GENERATORS[provider]

        print(f"\n{'='*60}")
        print(f"Model: {model_name} ({model_id})")
        print(f"{'='*60}")

        model_results = []
        for task in tasks:
            idx = task["test_index"]
            print(f"  Task {task['rank']} (test idx {idx})... ", end="", flush=True)

            t0 = time.time()
            generated = generate(model_id, SYSTEM_PROMPT, task["input"])
            elapsed = time.time() - t0

            model_results.append({
                "rank": task["rank"],
                "test_index": idx,
                "input": task["input"],
                "generated": generated,
                "ground_truth": task["ground_truth"],
                "elapsed_sec": round(elapsed, 1),
            })
            print(f"done ({elapsed:.1f}s)")

        results[model_name] = model_results

        # Save per-model file
        out_path = OUTPUT_DIR / f"inference_showcase_top3_{model_name.replace('.', '')}.json"
        with open(out_path, "w") as f:
            json.dump(model_results, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}")

    # Save combined file
    combined_path = OUTPUT_DIR / "inference_showcase_top3_all_models.json"
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nCombined results: {combined_path}")


if __name__ == "__main__":
    main()
