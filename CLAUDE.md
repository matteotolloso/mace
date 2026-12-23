# Agent guide — UQ for multi-fidelity atomistic models

Research fork of MACE: ensembles of MACE models with a mean-variance (MVE) head,
trained on low-fidelity (DFT), high-fidelity (coupled-cluster) or both
(pretrain -> fine-tune), studied through the aleatoric/epistemic decomposition under
distribution shift and during training. ICLR 2027 (2 / 2 / 2) withdrawn on 2026-11-19; the
work now heads for a Q1 journal. This repository holds code, data, experiments and results; the
manuscript is a separate Git repo synced with Overleaf (`manuscript/`, the ICLR 2027 text with the rebuttal
additions = base of the journal version; own CLAUDE.md). The paper is under review nowhere (2026-12-22).

**Start at `PROGRESS.md`** (current focus, job registry, finished studies; update it as you work).
Current front: the journal version. `papers/strategy/` holds the assessment, the cross-venue review
synthesis (verbatim reviews of NeurIPS 2026, RPS 2026, ICLR 2027), the development plan (`PLAN.md`,
tasks to claim once the user approves it) and `JOURNAL.md` (Q1 shortlist, improvements in priority
order). The ICLR rebuttal is condensed in `papers/strategy/REBUTTAL_iclr27.md`. Never message other agent
sessions; coordinate through those files.

## Orient cheaply (prefer these to reading files)

```bash
uq list | uq status | uq show <exp> | uq summary <exp> --test ood | uq where <old path> | uq --help
```

Experiments are `<dataset>/<model>-<uq>/<protocol>` (e.g. `ani1x-energy/mace-mve/lf-to-hf`);
legacy letters A-F, wA-wC are aliases (`uq show D`). `mace-mve` = ensembles of MVE members
(the paper's method); `mace-mse` = plain MSE ensembles, the EU-only baseline (2026-11, ANI only). Docs: `docs/README.md` indexes one
page per topic — read only the page you need; internal pages, not indexed there: `docs/leonardo.md`
(cluster), `docs/migration-2026-09.md` and `docs/restructure/` (old layout). Environment: `conda activate mace`
(Python 3.11, torch 2.4, e3nn 0.4.4; exact pins in `environment.yml`); `uq` is installed in
editable mode (`pip install --no-deps --no-build-isolation -e .` after adding a top-level package).

## Map

| Path | What |
|---|---|
| `uq/` | research package; `paths.py` is the only place that knows the layout; `registry.py` reads specs |
| `experiments/<id>/` | `experiment.yaml` (spec), `config.yaml` (MACE hyperparameters), `evaluation/` (tracked outputs; `split_<s>/` per split) |
| `data/<dataset>/` | `dataset.yaml` + `split_<s>/` (xyz/h5 ignored) |
| `runs/` | ignored, ~650 GB: `<id>/split_<s>/{checkpoints,results,logs,models}`, `active-learning/`, `wandb/` |
| `results/results.md` | ledger: the only source of citable numbers; `results/tables/` |
| `papers/figures/` | figure scripts (outputs in `out/`), `paper_numbers.py`, README = figure map |
| `papers/arxiv/` | arXiv bundle script and notes (arXiv version = older than `manuscript/`) |
| `papers/strategy/` | review summary (`REVIEWS.md`) and verbatim reviews, assessment, development plan, findings, literature |
| `mace/`, `tests/` | upstream MACE fork; MVE code only inside `### MVE ###` fences |

## Non-negotiable

- Five dataset splits (seeds 0-4) are the replicates; ten members (seeds 0-9) form one
  ensemble, never independent samples. Intervals are over splits. Never silently use
  fewer splits or members.
- LF->HF member (s, m) is fine-tuned from parent member (s, m). Checkpoints are selected
  per member by its own validation loss only (Gaussian NLL for `mace-mve`, energy MSE for
  the `mace-mse` baseline); test sets never select anything.
- **Never use more than 3 GPUs at the same time on this DGX**, counting every running job (shared
  machine; check `nvidia-smi`). `uq train` enforces it; `uq evaluate` uses one GPU. CINECA
  Leonardo has its own queues and budget (`docs/leonardo.md`).
- Never overwrite, delete, rename or retrain datasets, checkpoints, per-split evaluation
  outputs or results unless the user asks for that exact action.
- Never claim a result that is not in `results/results.md` (or read from a file an entry
  lists); record new ones with the `record-result` skill.
- Reportable reliability numbers use the support filter and `trim: 0.0`.
- Never reset or revert changes you did not make. Do not commit or push unless asked; standing
  exception: commit and push finished work to `dev` (since 2026-12-23).
- **Two branches.** `dev` is the working branch and holds everything; `main` is the public face for
  outside readers = `dev` minus the paths in `.internal/paths.txt`. Never commit to `main` or merge
  it into `dev`; update it with `bash .internal/publish_main.sh "<message>"`, then push, when the user asks
  or approves. New internal files go in that list; everything outside it is written for outside readers
  (no reviewers, ledger, plans or machine names; no links to internal files). The GitHub repository is
  public, so `dev` is readable too: nothing confidential in either branch.

## Working rules

- Build paths with `uq.paths` / `uq.registry`; never hard-code `runs/...` or letters in new code.
- Do not open `*_raw.csv` (5k-50k rows), `.npz`, checkpoints or W&B files to "look":
  use `uq summary`, `uq status`, or a pandas one-liner that prints a few numbers.
- Verify with the narrowest check: `uq check`; `python -m unittest discover -s uq/tests -t .`
  (71 tests, CPU; they pin every recorded experiment's commands); `uq evaluate <exp> --gpu G
  --dry-run`; `uq train ... --dry-run`.
- A change that alters numbers must be followed by `uq aggregate` (CPU) and a ledger entry.
- GPU inference is not bit-reproducible (EU varies ~5% relative per configuration).
- Epoch checkpoints exist only for every 5th epoch plus each member's best (pruned
  2026-09-26, `checkpoints/PRUNED.json`): finer epoch analyses need retraining.

Path-specific rules load automatically from `.claude/rules/` (evaluation/statistics,
experiments/data, active learning, paper, MACE fork). Procedures: skills
`train-experiment`, `evaluate-experiment`, `new-experiment`, `add-dataset`,
`paper-figures`, `record-result`.
