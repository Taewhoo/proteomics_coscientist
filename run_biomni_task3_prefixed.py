"""
Run Biomni Task 3 (test idx 17) with SFT model's plan injected as the first
AI message (replacing the model's own plan generation step).
Uses Claude Sonnet 4 as the agent LLM.
"""

import json
import os

os.chdir("/home/ubuntu/taewhoo/coscientist/work/Biomni")

from biomni.agent import A1
from langchain_core.messages import AIMessage, HumanMessage

# Load the task input
with open("/home/ubuntu/taewhoo/coscientist/work/logs/inference_showcase_top3.json") as f:
    tasks = json.load(f)

task3_input = tasks[2]["input"]  # rank 3, test_index 17

# Load the SFT model's generated plan
with open("/home/ubuntu/taewhoo/coscientist/work/logs/inference_eval_ckpt2500.json") as f:
    sft_results = json.load(f)

sft_plan = None
for r in sft_results:
    if r["index"] == 17:
        sft_plan = r["generated"].replace("<think>\n\n</think>\n\n", "")
        break

# Build the first AI message: the plan + first execute step
# The agent expects either <execute> or <solution> in every AI message.
# We present the plan and start executing Step 1 (PRIDE query).
first_ai_message = f"""I'll follow this plan to complete the analysis:

{sft_plan}

Let me start with Step 1: Download the proteomics dataset PXD013978 from ProteomeXchange.

<execute>
from biomni.tool.database import query_pride
result = query_pride("Get project details and file list for PXD013978")
print(result)
</execute>"""

print("=" * 60)
print("Task 3 (test idx 17): Limma Differential Abundance")
print("Model: Claude Sonnet 4 (SFT plan injected as first AI message)")
print("=" * 60)
print(f"\nInjected plan:\n{sft_plan}\n")

# Initialize the agent
agent = A1(
    path="/mnt/data/taewhoo/biomni_data",
    llm="claude-sonnet-4-20250514",
)

# Prepare resources (tool retrieval) using the original prompt
if agent.use_tool_retriever:
    selected_resources_names = agent._prepare_resources_for_retrieval(task3_input)
    agent.update_system_prompt_with_selected_resources(selected_resources_names)

# Inject the plan: HumanMessage (task) + AIMessage (plan + first step)
# instead of letting the model generate its own plan
inputs = {
    "messages": [
        HumanMessage(content=task3_input),
        AIMessage(content=first_ai_message),
    ],
    "next_step": "execute",  # skip generate, go straight to execute
}

agent.critic_count = 0
agent.user_task = task3_input
config = {"recursion_limit": 500, "configurable": {"thread_id": 42}}
agent.log = []

final_state = None
for s in agent.app.stream(inputs, stream_mode="values", config=config):
    message = s["messages"][-1]
    from biomni.agent.a1 import pretty_print
    out = pretty_print(message)
    agent.log.append(out)
    final_state = s

agent._conversation_state = final_state

# Extract final response
final_response = agent.log[-1] if agent.log else ""

# Save results
output = {
    "task_input": task3_input,
    "sft_plan": sft_plan,
    "injection_method": "AIMessage with plan + first execute step",
    "result_log": agent.log,
    "final_response": final_response,
}

output_path = "/home/ubuntu/taewhoo/coscientist/work/logs/biomni_task3_sonnet4_injected.json"
with open(output_path, "w") as f:
    json.dump(output, f, indent=2, ensure_ascii=False, default=str)

print(f"\nResults saved to {output_path}")
