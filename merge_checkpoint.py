import os
import sys

CHECKPOINT  = sys.argv[1] if len(sys.argv) > 1 else "/workspace/work/output/unsloth/Qwen3-32B/checkpoint-350"
MERGED_DIR  = CHECKPOINT + "_merged_16bit"
HF_CACHE    = "/workspace/work/.cache/huggingface"
os.environ["HF_HOME"] = HF_CACHE

from unsloth import FastLanguageModel

print(f"Loading base model + LoRA from: {CHECKPOINT}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name    = CHECKPOINT,
    max_seq_length= 2048,
    load_in_4bit  = False,
)

print(f"Merging and saving to: {MERGED_DIR}")
model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")
print("Done.")
