# moa-clinical-rag

A role-specialized Mixture-of-Agents for clinical outcome prediction from electronic health
records. Two label-blind analysts each compare the target patient against one retrieved
similar patient — one with the same recorded outcome, one with the opposite — and a final
integrator reconciles the two readings, issues its own query for medical knowledge, and
produces the risk score. The pipeline is training-free and runs on open-weight models, so it
can be hosted locally.

Evaluated on MIMIC-III and MIMIC-IV for in-hospital mortality and 15-day readmission.

## What is and is not in this repository

**Included:** the agent pipeline and its prompts, the runners for every experimental
configuration, the exemplar-selection and data-preparation code, and the metrics and analysis
scripts.

**Not included:** any patient data, the evaluation manifests, the saved model outputs, or the
MedRAG corpus and its index.

MIMIC-III and MIMIC-IV are available only under the PhysioNet Credentialed Health Data Use
Agreement, so nothing derived from them is distributed here — **including the model
predictions**. The verification and analysis scripts under `src/metrics/` therefore operate on
outputs you generate yourself; a fresh clone cannot regenerate the reported tables without
first obtaining the data and re-running the pipeline. The MedRAG corpus is several hundred
gigabytes and is rebuilt from public sources rather than shipped.

## Layout

| path | contents |
|---|---|
| `src/agents/` | the analyst and integrator prompts, and the multi-agent call sequence |
| `src/datasets/` | data adapter, exemplar selection, contrastive preprocessing, sampling |
| `src/metrics/` | metric computation, table verification, threshold/ROC analysis, discrimination slope |
| `scripts/` | one entry point per experimental configuration, plus model backends and launchers |
| `config/` | path configuration |
| `patches/` | helper for obtaining KARE, which supplies the MIMIC data pipeline |

## Setup

```bash
pip install -r requirements.txt
cp config/paths.example.yaml config/paths.yaml   # then edit
```

`config/paths.yaml` points at your data locations and is not tracked. Two environment
variables matter: `KEYS_DIR`, the directory holding your API-key shell scripts, and
`MOA_ROOT`, which overrides repository-root detection if you run the scripts from an unusual
working directory.

To obtain the MIMIC data pipeline:

```bash
bash patches/setup_kare.sh
```

Then follow KARE's instructions to build the EHR splits, and set `kare_data_dir` and
`manifest_dir` in `config/paths.yaml`.

## Running a prediction

Each patient costs four model calls: shared knowledge retrieval, the two analysts, then the
integrator's query turn and its final answer turn.

```bash
python scripts/run_condition_A_oss.py \
    --task mortality --dataset mimic4 \
    --backend oss                       # oss | qwen | openrouter

python scripts/compute_metrics.py --logs_dir results/<condition>/logs
```

`--backend` selects which model fills every role; the factorial runners
(`run_condition_{B..G}*.py`) vary the assignment per role. `--no_rag` gives the
retrieval-disabled twin of the same pipeline, and `run_condition_H_rag.py --include_similars`
runs the single-agent comparison.

The integrator's retrieval is forced rather than optional. This is deliberate: gpt-oss-120B
emits a `<search>` call roughly 5% of the time against GPT-4o's ~86%, so leaving it to the
model would make the retrieval condition incomparable across model families.

## Using a different dataset

The dataset boundary is the manifest, not a class. Every runner reads a parquet with five
columns:

| column | meaning |
|---|---|
| `sample_id` | stable unique key; becomes the output filename |
| `patient_context` | the target patient rendered as text |
| `positive_similars` | exemplar text for the same-outcome neighbour, with its outcome appended |
| `negative_similars` | the same for the opposite-outcome neighbour |
| `label` | ground truth; used only for evaluation and never placed in a prompt |

Produce that and nothing above it changes — the analysts, the integrator, the knowledge
retrieval and the metrics are all dataset-independent. `src/datasets/kare_data_adapter.py`
builds the manifest from the KARE tree and `src/datasets/improved_faiss_retrieval.py` selects
the exemplars; those two are the files to read when porting to another cohort.

**One inconsistency to be aware of when reimplementing.** Exemplar selection treats `positive`
as *the neighbour sharing the target's outcome*, so the retrieved pair is always one positive
and one negative case for every target. The integrator prompt, however, describes the first
analyst's case as the positive-outcome case. The two readings agree only when the target is
itself a positive case. Pick one convention and make the prompt agree with it.

## Acknowledgements

This work builds on several public projects:

- **KARE** — Jiang, Xiao, Jiang, Bhatia, Kass-Hout, Sun and Han, *Reasoning-Enhanced Healthcare
  Predictions with Knowledge Graph Community Retrieval*, ICLR 2025
  ([arXiv:2410.04585](https://arxiv.org/abs/2410.04585),
  [repository](https://github.com/pat-jj/KARE)). Source of the evaluation splits, the EHR
  preparation pipeline, and the contrastive similar-patient exemplar design.
- **MedRAG / MedCPT / MedCorp** — Xiong et al.
  ([repository](https://github.com/Teddy-XiongGZ/MedRAG)), used for medical-knowledge retrieval.
- **UMLS** — Bodenreider, *The Unified Medical Language System*, 2004.
- **MIMIC-III** and **MIMIC-IV**, distributed by PhysioNet under credentialed access.

## Citation

This code accompanies *Role-Specialized Mixture-of-Agents with Open-Weight LLMs for Clinical
Prediction*, to appear at the DAIH workshop, COLM 2026. The full reference and a BibTeX entry
will be added here with the camera-ready version.

## Use of this code

No license is granted. All rights reserved. The code is published so that the work can be
inspected and reviewed; please contact the authors regarding any other use.
