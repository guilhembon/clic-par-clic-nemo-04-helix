"""Scores the HR assistant with a judge model, through the NeMo Helix control plane."""
import argparse
import json
import math
from collections import Counter

from nemo_evals.sdk import Evaluator
from nemo_helix_plugin.client.client import NemoClient
from nhx_evals_sdk import (InferenceParams, JSONScoreParser, LLMJudgeMetric,
                           ModelRef, RangeScore, RunConfigOnlineModel)

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--questions", default="hr-questions.jsonl")
args = parser.parse_args()

# The dataset: the questions of module 3
with open(args.questions, encoding="utf-8") as file:
    questions = [json.loads(line) for line in file]

# The target: the HR assistant, a model served by the Helix gateway
INSTRUCTIONS = (
    "You are the HR assistant of Example Organization. You answer in the language "
    "of the question, politely, in four sentences at most. Repeat the dates, "
    "durations and amounts of the question, say which department to contact and "
    "whether a supporting document is required. Never invent a rule of the organization."
)
assistant = {
    "messages": [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": "{{ item.question }}"},
    ],
    "reasoning_effort": "none",  # reasoning off: faster, cheaper
}

# The judge: a large Nemotron, a rubric from one to five
RUBRIC = (
    "You score the answer of an HR assistant. Does the answer cover the "
    "expected elements? Score from 1 (none) to 5 (all), and a justification "
    "in one short sentence, twenty words at most, in English."
)
judge = LLMJudgeMetric(
    model=ModelRef(root="default/nvidia-nemotron-3-super-120b-a12b"),
    scores=[RangeScore(name="score", minimum=1, maximum=5, is_integer=True,
                       parser=JSONScoreParser(json_path="score"))],
    structured_output={"schema": {
        "type": "object",
        "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5},
                       "justification": {"type": "string"}},
        "required": ["score", "justification"],
    }},
    prompt_template={
        "messages": [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": (
                "Question: {{ item.question }}\n"
                "Expected elements: {{ item.expected_answer.elements | join(' ; ') }}\n"
                "Department: {{ item.expected_answer.contact_department }}\n"
                "Assistant's answer: {{ sample.output_text }}"
            )},
        ],
        "reasoning_effort": "none",
    },
)

# The job: submitted to the control plane, which queries the assistant, then the judge
client = NemoClient.from_config()
job = Evaluator.from_client(client).submit(
    metric=judge,
    dataset=questions,
    target=ModelRef(root=f"default/{args.model}"),
    prompt_template=assistant,
    config=RunConfigOnlineModel(parallelism=4, inference=InferenceParams(
        temperature=0.2, max_tokens=400)),
)
print(f"Job submitted: {job.name}")
job.wait_until_done()
result = job.get_result()

# The result: mean score, score distribution, one justification
rows = [(row, float(row.metrics["llm-judge"][0].value)) for row in result.row_scores
        if row.metrics.get("llm-judge")]
rows = [(row, int(score)) for row, score in rows if not math.isnan(score)]
scores = [score for _, score in rows]
mean = sum(scores) / len(scores)
print(f"\nModel: {args.model}")
print(f"Mean score: {mean:.1f} out of 5 ({len(scores)} questions scored)")
distribution = Counter(scores)
for score in range(5, 0, -1):
    print(f"  {score}  {'█' * 2 * distribution[score]:<26} {distribution[score]}")

example, score = min(rows, key=lambda pair: pair[1])
verdict = json.loads(example.requests[-1]["response"]["choices"][0]["message"]["content"])
print(f"\nLowest score ({score}): {example.item['question']}")
print(f"  Judge: {verdict['justification']}")

# Keep the job name, for the comparison
try:
    with open("evaluations.json", encoding="utf-8") as file:
        evaluations = json.load(file)
except FileNotFoundError:
    evaluations = {}
evaluations[args.model] = job.name
with open("evaluations.json", "w", encoding="utf-8") as file:
    json.dump(evaluations, file, indent=2)
