"""Compares the evaluations kept by NeMo Helix: score, duration and cost, model by model."""
import json
import math

from nemo_evals.sdk import Evaluator
from nemo_helix_plugin.client.client import NemoClient

evaluator = Evaluator.from_client(NemoClient.from_config())
with open("evaluations.json", encoding="utf-8") as file:
    evaluations = json.load(file)

ranking = []
for model, name in evaluations.items():
    result = evaluator.get_job_resource(name).get_result()
    scores, durations, cost = [], [], 0.0
    for row in result.row_scores:
        score = float(row.metrics["llm-judge"][0].value) if row.metrics.get("llm-judge") else math.nan
        if not math.isnan(score):
            scores.append(score)
        durations.append(row.runtime_sec)
        # Every request kept by Helix carries its tokens and cost: assistant and judge
        cost += sum(r["response"]["usage"].get("cost") or 0 for r in row.requests)
    ranking.append((model, sum(scores) / len(scores), sum(durations) / len(durations), cost))

print(f"{'Model':<34} {'Score':>5} {'Time per question':>18} {'Cost (all questions)':>21}")
for model, score, duration, cost in sorted(ranking, key=lambda r: -r[1]):
    print(f"{model:<34} {score:>5.1f} {duration:>16.1f} s {cost:>19.4f} $")
