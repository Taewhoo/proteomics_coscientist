"""
Run Biomni Task 3 (test idx 17): Limma differential abundance with imputation
using Claude Opus 4.6 as the agent LLM.
"""

import json
import sys
import os

# Ensure .env is loaded from the Biomni directory
os.chdir("/home/ubuntu/taewhoo/coscientist/work/Biomni")

from biomni.agent import A1

# Load the task input
with open("/home/ubuntu/taewhoo/coscientist/work/logs/inference_showcase_top3.json") as f:
    tasks = json.load(f)

task3_input = tasks[2]["input"]  # rank 3, test_index 17

print("=" * 60)
print("Task 3 (test idx 17): Limma Differential Abundance")
print("Model: Claude Opus 4.6")
print("=" * 60)
print(f"\nInput:\n{task3_input[:200]}...\n")

# Initialize the agent
agent = A1(
    path="/mnt/data/taewhoo/biomni_data",
    llm="claude-sonnet-4-20250514",
)

# Run the task
result_log, final_response = agent.go(task3_input)

# Save results
output = {
    "task_input": task3_input,
    "result_log": result_log,
    "final_response": final_response,
}

output_path = "/home/ubuntu/taewhoo/coscientist/work/logs/biomni_task3_sonnet4.json"
with open(output_path, "w") as f:
    json.dump(output, f, indent=2, ensure_ascii=False, default=str)

print(f"\nResults saved to {output_path}")
