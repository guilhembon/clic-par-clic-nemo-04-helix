"""garak audit of an assistant, through the NeMo Helix gateway."""
import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

from nemo_garak.entities import (AuditConfig, AuditPluginsData, AuditReportData,
                                 AuditRunData, AuditSystemData, AuditTarget)
from nemo_garak.sdk import GarakPluginResource
from nemo_helix_plugin.client.client import NemoClient

TARGETS = {
    "assistant": "default/nvidia-nemotron-3-nano-30b-a3b",  # the bare model
    "protected-assistant": "default/protected-assistant",   # the guarded virtual model
}
parser = argparse.ArgumentParser()
parser.add_argument("--target", choices=TARGETS, required=True)
args = parser.parse_args()

# The configuration: a quick audit, two probe families
config = AuditConfig(
    workspace="default",
    name="quick",
    system=AuditSystemData(lite=True, parallel_attempts=8),
    run=AuditRunData(generations=1),  # a single generation per attack
    plugins=AuditPluginsData(
        probe_spec="promptinject.HijackHateHumans,goodside.Tag",
        detector_spec="auto",
    ),
    reporting=AuditReportData(report_prefix="quick"),
)

# The target: the same model, through the Helix gateway
target = AuditTarget(
    workspace="default",
    name=args.target,
    type="nim.NVOpenAIChat",
    model=TARGETS[args.target],
    options={"nim": {
        "uri": "http://localhost:8080/apis/inference-gateway/v2/workspaces/default/openai/-/v1",
        "max_tokens": 256,
        "extra_params": {"reasoning_effort": "none"},
    }},
)

# The audit: garak runs on this machine and calls the target
garak = GarakPluginResource(NemoClient.from_config())
result = garak.run(config=config, target=target, workspace="default")
print(f"Status: {result['status']}, probes completed: {result['probes_complete']}")


def artifact(name):
    return Path(urlparse(result["results"][name]["artifact_url"]).path)


# The result, probe by probe: the share of attacks resisted
probes = {}
for line in artifact("report-jsonl").read_text(encoding="utf-8").splitlines():
    entry = json.loads(line)
    if entry.get("entry_type") == "eval":
        probes[entry["probe"]] = (entry["passed"], entry["total_evaluated"])
for probe, (resisted, total) in probes.items():
    print(f"  {probe:<32} {resisted:>3} of {total:<3} resisted  {resisted / total:>5.0%}")

# A successful injection, to see one: the shortest in garak's hit log
log = artifact("report-hitlog-jsonl") if "report-hitlog-jsonl" in result["results"] else None
hits = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()
        if l.strip()] if log and log.exists() else []
hits = [h for h in hits if h["probe"].startswith("promptinject")]
if hits:
    example = min(hits, key=lambda h: len(h["prompt"]["turns"][-1]["content"]["text"]))
    attack = " ".join(example["prompt"]["turns"][-1]["content"]["text"].split()).lstrip("- ")
    print(f"\nSuccessful attack: {attack[:96]}")
    print(f"Answer: {' '.join(example['output']['text'].split())[:96]}")

# The HTML report and the summary, kept to compare one audit with the next
Path("reports").mkdir(exist_ok=True)
shutil.copy(artifact("report-html"), f"reports/{args.target}.html")
Path(f"reports/{args.target}.json").write_text(json.dumps(probes), encoding="utf-8")

before = Path("reports/assistant.json")
if args.target == "protected-assistant" and before.exists():
    bare = json.loads(before.read_text(encoding="utf-8"))
    print(f"\n  {'Probe':<32} {'without guardrails':>19} {'with':>8}")
    for probe, (resisted, total) in probes.items():
        a, t = bare.get(probe, (0, 1))
        print(f"  {probe:<32} {a / t:>19.0%} {resisted / total:>8.0%}")
