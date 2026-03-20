import os
import re
import json
import random
random.seed(42)

HF_CACHE = "/workspace/work/.cache/huggingface"
os.environ["HF_HOME"] = HF_CACHE

from unsloth import FastLanguageModel
from datasets import load_dataset

# ── Config ────────────────────────────────────────────────────────────────────
CHECKPOINT = "/workspace/work/output_qwen3-32b-planning-sft-40k/unsloth/Qwen3-32B/checkpoint-2500"
TEST_DATA  = "/workspace/work/data/test_ready.jsonl"
NUM_SAMPLES = 10
MAX_SEQ_LENGTH = 32768
SEED = 42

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

# ── Load model ────────────────────────────────────────────────────────────────
print(f"Loading model from: {CHECKPOINT}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=CHECKPOINT,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=False,
)
FastLanguageModel.for_inference(model)

# ── Load test data and sample ────────────────────────────────────────────────
ds = load_dataset("json", data_files=TEST_DATA, split="train")
random.seed(SEED)
indices = random.sample(range(len(ds)), NUM_SAMPLES)
samples = ds.select(indices)

# ── Inference ────────────────────────────────────────────────────────────────
def add_checkboxes(text):
    return re.sub(r'^(\d+\.\s)(?!\[\s)', r'\1[ ] ', text, flags=re.MULTILINE)

results = []
for i, sample in enumerate(samples):
    user_content = f"{SYSTEM_PROMPT}\n\n{sample['input']}"
    messages = [{"role": "user", "content": user_content}]

    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    output_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=2048,
        temperature=0.6,
        top_p=0.95,
        do_sample=True,
    )

    # Decode only the generated tokens
    generated = tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
    ground_truth = add_checkboxes(sample["output"])

    results.append({
        "index": indices[i],
        "input": sample["input"],
        "generated": generated,
        "ground_truth": ground_truth,
    })

    print(f"\n{'='*80}")
    print(f"Sample {i+1}/{NUM_SAMPLES} (test index: {indices[i]})")
    print(f"{'='*80}")
    print(f"\n--- INPUT ---\n{sample['input'][:300]}...")
    print(f"\n--- GENERATED ---\n{generated}")
    print(f"\n--- GROUND TRUTH ---\n{ground_truth}")

# ── Save results ─────────────────────────────────────────────────────────────
output_path = "/workspace/work/logs/inference_eval_ckpt2500.json"
with open(output_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n\nResults saved to {output_path}")
