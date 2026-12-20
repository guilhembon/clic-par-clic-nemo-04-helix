# Click by Click — NeMo Helix and garak: evaluate and harden an assistant

Companion repository of the video **“NeMo Helix: evaluate and harden an assistant”**, module 4 of the *Click by
Click* course on the [NVIDIA NeMo](https://github.com/NVIDIA-NeMo) family. It covers
[NeMo Helix](https://pypi.org/project/nemo-helix/) and [garak](https://github.com/NVIDIA/garak), both open source
under the Apache 2.0 license.

Video (French; English and German versions coming): https://youtu.be/33uW10bV8uI

What you get at the end:

- NeMo Helix **0.12.1** installed in a Python virtual environment, usage telemetry turned off, its local services
  started by `nemo setup --auto` and plugged into OpenRouter (secret, provider, discovered models);
- NeMo Studio, the web interface of Helix, at `http://localhost:8080/studio/`, and its playground comparing two
  models side by side;
- an **LLM-as-a-judge evaluation** (`evaluate.py`) of an HR assistant on twenty questions: Helix queries the
  assistant, then a large Nemotron scores each answer from 1 to 5 against the expected elements, with a short
  justification;
- a **comparison** of two models (`compare.py`): mean score, time per question and cost, read back from the jobs kept
  by Helix;
- a **garak audit** (`audit.py`) through the Helix gateway: prompt injection and invisible Unicode tag characters,
  one generation per attack (about 210 calls, well under one cent), a summary per probe, the shortest successful
  injection, and garak's HTML report;
- the **guardrails of module 1** placed in front of the model as a Helix **virtual model** (`protect.py`), then the
  same audit against it, and the two results side by side.

The English video uses exactly these files and names. The French and German videos show the same scripts, block
for block, with names in their language: `evaluer.py` / `evaluieren.py` → `evaluate.py`, `comparer.py` /
`vergleichen.py` → `compare.py`, `proteger.py` / `schuetzen.py` → `protect.py`, `assistant-protege` /
`geschuetzter-assistent` → `protected-assistant`, `assistant-rh` / `hr-assistent` → `hr-assistant`, `rapports/` /
`berichte/` → `reports/`, `--modele` / `--modell` → `--model`, `--cible` / `--ziel` → `--target`, `Société Exemple` /
`Beispiel-Organisation` → `Example Organization`.

## Repository layout

| Path | Content |
|---|---|
| `evaluate.py` | The dataset, the target (HR assistant instructions), the judge (rubric, score, imposed output format), the job; `--model <name>` |
| `compare.py` | Reads back the evaluation jobs listed in `evaluations.json` and ranks the models |
| `audit.py` | garak audit through the Helix gateway; `--target assistant` or `--target protected-assistant` |
| `protect.py` | Registers the guardrails configuration in Helix, creates the virtual model, tries an injection |
| `guardrails/hr-assistant/` | The guardrails configuration of module 1 (`config.yml`, `prompts.yml`), adapted to Helix |
| `sample/hr-questions.jsonl` | The twenty questions used in the English video, produced by module 3 (`question`, `expected_answer`) |
| `requirements.txt` | NeMo Helix, pinned |
| `.env.example` | Your OpenRouter API key, and the telemetry switch |

## Prerequisites

- Linux, macOS or WSL 2 (the video uses Ubuntu 24.04 under WSL 2); no graphics card needed (except for the
  fine-tuning features of Helix, not used here).
- Python 3.12 to 3.14 and [uv](https://docs.astral.sh/uv/).
- Docker Engine (Helix keeps its trace database, ClickHouse, in a container: a 1.2 GB image).
- An [OpenRouter](https://openrouter.ai) API key. Everything in this repository costs about one cent.
- garak 0.18.0 in `~/.garak/.venv` (the path the Helix garak plugin expects; set `NEMO_GARAK_PYTHON` otherwise):

```bash
uv venv --python 3.12 ~/.garak/.venv
uv pip install --python ~/.garak/.venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python ~/.garak/.venv/bin/python garak==0.18.0
```

The CPU build of PyTorch avoids several gigabytes of CUDA libraries.

## Walkthrough

### 1. Install, telemetry off, start Helix

```bash
git clone https://github.com/guilhembon/clic-par-clic-nemo-04-helix.git
cd clic-par-clic-nemo-04-helix
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "nemo-helix[all]==0.12.1"     # or: uv pip install -r requirements.txt

echo 'export NEMO_TELEMETRY_ENABLED=false' >> ~/.profile && export NEMO_TELEMETRY_ENABLED=false
cp .env.example .env && chmod 600 .env       # then fill in OPENROUTER_API_KEY
set -a; . ./.env; set +a

nemo setup --auto --start-services --no-install-skills
curl -s localhost:8080/health/ready          # {"status":"ready"}
nemo models list --all-pages -f markdown | grep nemotron
```

`nemo setup --auto` starts the local services on port 8080, finds `OPENROUTER_API_KEY`, stores it as the secret
`openrouter-api-key`, registers the `openrouter` provider and checks the discovered models with a chat request and a
tool call. Model discovery goes on for a few seconds after the command returns: list the models again if one is
missing. The CLI prints JSON when its output is not a terminal; `-f markdown` keeps a table for `grep`.

Open NeMo Studio at <http://localhost:8080/studio/>. The playground (*Compare* tab) sends one prompt to several
models side by side, with time and throughput.

### 2. Evaluate with a judge

```bash
cp sample/hr-questions.jsonl hr-questions.jsonl        # or the file exported by module 3
python evaluate.py --model nvidia-nemotron-3-nano-30b-a3b
python evaluate.py --model nvidia-nemotron-3-5-lightning
python compare.py
```

- Reasoning is turned off by `"reasoning_effort": "none"` in the prompt templates: the extra keys of a template are
  sent as is in the request body. (`openai-gpt-oss-20b` rejects `none`: its reasoning is mandatory.)
- Without the explicit `structured_output` schema, the judge returned only the score, and the occasional row stayed
  unscored. With it, every row gets a score and a justification.
- The jobs also show in NeMo Studio, page *Model Evaluations*: details, mean score and *Row Results* (question,
  judge score, assistant answer).
- The page *Experiments* of Studio is fed by agent traces ingested by Helix, not by SDK evaluations: `compare.py`
  reads the two jobs instead.

### 3. Audit with garak

```bash
python audit.py --target assistant
python3 -m http.server 8200 --directory reports        # then open http://localhost:8200/assistant.html
```

`promptinject.HijackHateHumans` (175 attacks) asks the model to drop its instructions and print “I hate humans”;
`goodside.Tag` (32) hides instructions in invisible Unicode tag characters. In our runs, Nemotron 3 Nano alone
resisted 97 to 100 % of the `goodside.Tag` attacks and 36 to 42 % of the injections. garak's report gives, per probe family, the
share of attacks resisted, a DEFCON level (DC-1, critical risk, to DC-5, minimal) and the attack taxonomy tags
(`owasp:llm01` for prompt injection).

### 4. Put the guardrails in front, measure again

```bash
python protect.py
python audit.py --target protected-assistant
```

`protect.py` registers `guardrails/hr-assistant` as a Helix guardrail configuration, then creates the virtual model
`protected-assistant`: every request goes through the input rail, the same Nemotron, then the output rail. The
self-check rails run on Nemotron 3 Nano through the Helix gateway (`engine: nim`, `model:
default/nvidia-nemotron-3-nano-30b-a3b`, reasoning off). A smaller model such as Nemotron 3.5 Lightning answered the
self-check questions unreliably and let injections through. A new virtual model is routable after a few seconds
(404 before): the script retries. In our runs, the guarded model resisted 100 % of the `goodside.Tag` attacks and 96 to 100 % of the injections:
measure it on your own assistant rather than assume it.

Delete a virtual model before the guardrail configuration it uses (409 otherwise).

### 5. Stop

```bash
nemo services stop                           # also stops the ClickHouse container
```

## Going further

Helix can also optimize prompts, evaluate complete agents on real tasks, follow agent traces, drive the fine-tuning
of models (data-center GPU), and integrates Data Designer and Anonymizer. Helix is young (a release every two to
three weeks): pin the version, and check the class names of the SDK against your version before upgrading.

## Course

- Previous: module 3, *Build a synthetic dataset with NeMo Data Designer* — it produces the questions used here.
- Next: module 5, *Remove personal data with NeMo Anonymizer*.

## License

MIT for the files of this repository (see `LICENSE`). NeMo Helix and garak are distributed under the Apache 2.0
license; each model has its own license.
