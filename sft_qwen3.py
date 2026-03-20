import os
import re
import gc
import torch
import torch.utils.checkpoint as _torch_ckpt

# Force use_reentrant=False globally — reentrant checkpointing causes DDP hooks
# to fire twice for the same parameter, crashing multi-GPU training.
_orig_checkpoint = _torch_ckpt.checkpoint
def _non_reentrant_checkpoint(function, *args, use_reentrant=False, **kwargs):
    return _orig_checkpoint(function, *args, use_reentrant=False, **kwargs)
_torch_ckpt.checkpoint = _non_reentrant_checkpoint

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ── Config ────────────────────────────────────────────────────────────────────
# MODEL_NAME     = "unsloth/Qwen3.5-35B-A3B"
MODEL_NAME     = "unsloth/Qwen3-32B"
TRAIN_DATA     = "/workspace/work/data/train_ready.jsonl"
EVAL_DATA      = "/workspace/work/data/test_ready.jsonl"
HF_CACHE       = "/workspace/work/.cache/huggingface"
RUN_NAME       = "qwen3-32b-planning-sft-40k"
OUTPUT_DIR     = f"/workspace/work/output_{RUN_NAME}/{MODEL_NAME}"
MAX_SEQ_LENGTH = 32768
LORA_RANK      = 32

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

# ── Environment ───────────────────────────────────────────────────────────────
os.environ["HF_HOME"]                       = HF_CACHE
os.environ["UNSLOTH_MOE_DISABLE_AUTOTUNE"]  = "1"
os.environ["WANDB_PROJECT"]                 = "coscientist-sft"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]       = "expandable_segments:True"

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))

# ── Model ─────────────────────────────────────────────────────────────────────
# model, processor = FastLanguageModel.from_pretrained(
#     MODEL_NAME,
#     max_seq_length=MAX_SEQ_LENGTH,
#     load_in_4bit=False,
#     fast_inference=False,
# )
# tokenizer = processor.tokenizer

# model = FastLanguageModel.get_peft_model(
#     model,
#     r=LORA_RANK,
#     target_modules=[
#         "q_proj", "k_proj", "v_proj", "o_proj",
#         "gate_proj", "up_proj", "down_proj", "gate_up_proj",
#     ],
#     lora_alpha=LORA_RANK * 2,
#     use_gradient_checkpointing=True,
#     random_state=3407,
#     bias="none",
# )

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_NAME,
    max_seq_length = MAX_SEQ_LENGTH,
    load_in_4bit = False,
    full_finetuning = False,
    device_map = {"": LOCAL_RANK},  # pin each DDP rank to its own GPU
)

model = FastLanguageModel.get_peft_model(
    model,
    r = LORA_RANK,           # Choose any number > 0! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = LORA_RANK * 2,  # Best to choose alpha = rank or rank*2
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = True,
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)

# ── Data ──────────────────────────────────────────────────────────────────────
def add_checkboxes(text):
    """Convert '1. Step text' → '1. [ ] Step text' for each numbered line."""
    return re.sub(r'^(\d+\.\s)(?!\[\s)', r'\1[ ] ', text, flags=re.MULTILINE)

def format_dataset(path):
    ds = load_dataset("json", data_files=path, split="train")
    ds = ds.map(
        lambda examples: {
            "conversations": [
                [
                    {"role": "user",      "content": f"{SYSTEM_PROMPT}\n\n{inp}"},
                    {"role": "assistant", "content": add_checkboxes(out)},
                ]
                for inp, out in zip(examples["input"], examples["output"])
            ]
        },
        batched=True,
    )
    ds = ds.map(
        lambda examples: {
            "text": [
                tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
                for c in examples["conversations"]
            ]
        },
        batched=True,
    )
    return ds

dataset      = format_dataset(TRAIN_DATA)
eval_dataset = format_dataset(EVAL_DATA)

# ── Training ──────────────────────────────────────────────────────────────────
# trainer = SFTTrainer(
#     model=model,
#     tokenizer=tokenizer,
#     train_dataset=dataset,
#     args=SFTConfig(
#         output_dir=OUTPUT_DIR,
#         dataset_text_field="text",
#         per_device_train_batch_size=1,
#         gradient_accumulation_steps=1,
#         warmup_steps=5,
#         max_steps=50,
#         learning_rate=2e-4,
#         logging_steps=5,
#         save_steps=10,
#         save_total_limit=3,
#         optim="adamw_8bit",
#         weight_decay=0.001,
#         lr_scheduler_type="linear",
#         seed=3407,
#         report_to="none",
#     ),
# )
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    eval_dataset = eval_dataset,
    args = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field = "text",
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps = 10,
        num_train_epochs = 3,
        learning_rate = 2e-4,
        logging_steps = 1,
        eval_strategy = "steps",
        eval_steps = 100,
        save_strategy = "steps",
        save_steps = 100,
        save_total_limit = None,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        ddp_find_unused_parameters = False,
        report_to = "wandb",
        run_name = RUN_NAME,
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

trainer.train()

# ── Save LoRA adapters ────────────────────────────────────────────────────────
lora_dir = os.path.join(OUTPUT_DIR, "lora")
model.save_pretrained(lora_dir)
tokenizer.save_pretrained(lora_dir)
print(f"LoRA adapters saved to {lora_dir}")
