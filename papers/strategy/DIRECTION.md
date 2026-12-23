# Direction review, 2026-12-23

Written at the user's request while the forces campaign runs: where the field is going, whether this
work is useful, an answer to five objections raised by the user, and a proposed change of direction.
**It is a proposal: nothing here is approved or launched.** If approved, it replaces the thesis of
[`PLAN.md`](PLAN.md) (Section 2) and the priority order of [`JOURNAL.md`](JOURNAL.md) (Section 2).

Numbers marked **[D]** are planning evidence, not paper results: ledger entry "2026-12-23 Direction
diagnostics" (status draft), output `results/tables/direction_diagnostics.txt`. Other numbers name
their ledger entry. Papers are listed, with how far each was read, in
[`LITERATURE.md`](LITERATURE.md) Section 5; the reading order is in Section 11. Opinions are the assessor's (an AI agent), to be challenged.

## 1. In short

1. **The question is right and still open.** Potentials pretrained on DFT and fine-tuned on a few
   beyond-DFT labels became common in 2026, and their papers give no calibrated error bars.
2. **The setting is wrong for that question.** With energies only, the model error is as large as the
   DFT-to-CC difference or larger, so we mostly measured "ten times more labels", not "a change of fidelity".
3. **The headline claims are weaker than they look.** At equal labelling cost most of the accuracy
   gain disappears, and the ranking gain is mostly what the better accuracy predicts.
4. **Training with forces changes the picture**, including one of the paper's four findings (first
   look, one split). The forces campaign is the main experiment, not a robustness check.
5. **Proposed direction:** one paper that puts *labelling cost* on the x-axis and *trustworthy error
   bars* on the y-axis, with forces in the cheap stage, ending in a simulation-level observable whose
   error bar is checked against coupled cluster. The user's five objections are the parts of that paper.

## 2. Where the field is going

| Trend | Evidence (2026 unless noted) | Consequence for us |
|---|---|---|
| Fine-tuning a DFT-pretrained potential to CC, QMC or even quantum-computer labels is routine | PARC (UMA + CC energies of 9,534 reactions, barriers below 1 kcal/mol); CC-quality water, toluene in water, MoS2 at QMC level; 14 reference configurations in one case | our topic is now a real use case; reaching CC accuracy is no longer a result by itself |
| Error bars are missing there | keyword search in the full text of ten such papers: one uses an extrapolation grade, none reports calibrated error bars for the potential | **the gap this work can fill** |
| Cost-aware data generation | Vinod & Zaspel (cost-matched comparison **on ANI-1ccx**), Setinek et al. (optimal fidelity mix at fixed budget, 7,000 runs, PDEs), Gardner et al. (DFT x CC label grid **on ANI-1ccx with MACE**) | the accuracy side of the budget question is taken; none of them evaluates uncertainty |
| Uncertainty moves to one model plus a cheap head or a feature-space distance | PROBE, last-layer (LLPR) workflows, NTK kernels, extrapolation grades, pretrained uncertainty heads | ten independently pretrained models are a reference, not something people will deploy |
| Evaluation moves from test error to simulations and decisions | "Diagnostic accuracy is not deployment value"; reference-free certification; delta-learning vs fine-tuning judged by simulation outcome | a paper that stops at AUSE and ENCE will look incomplete |
| "Ranking transfers, calibration does not" is no longer only ours | Schmid et al. (2026-10-30, four days after our arXiv version) report it for uncertainty heads pretrained on materials data | our thesis needs more than this statement |

## 3. Is the work, as it is, useful to someone?

**Today: to few people.** What holds and can be reused:

- the warning that a variance head becomes overconfident within a few epochs of fine-tuning on
  scarce labels, with ablations that locate the cause (ledger 2026-11-07/08);
- a controlled benchmark with five splits, provenance and paired statistics, which is rare here.

What limits it:

- **The regime.** After refitting per-element offsets, DFT and CC labels differ by 18.7 / 18.9
  meV/atom (System-ID / OOD) and 13.3 / 25.6 (Energy-ID / OOD) [D]. The pretrained model scored on CC has an
  RMSE of 35.7 on System-OOD and 57.0 on Energy-OOD (ledger 2026-11-07, pretrain-only), so roughly
  70-80% of its squared error there is ordinary DFT generalization error, not fidelity (assuming the
  two are independent). Fine-tuning on 5k CC labels does not significantly lower the OOD RMSE (System-OOD
  x0.89 [0.76, 1.04], Energy-OOD x1.03), although the typical error improves (System-OOD MAE 16.0 -> 9.4 [D]).
- **Finding (i), "pretraining improves ranking", is mostly an accuracy effect.** The trend of AUSE
  against MAE over the four single-fidelity ensembles predicts the LF->HF value in distribution (System-ID 0.207
  predicted, 0.205 observed; Energy-ID 0.262 and 0.246); LF->HF does better than the trend on System-OOD
  (0.195, 0.163) and worse on Energy-OOD (0.114, 0.143) [D].
- **Finding (ii), "energy extrapolation breaks calibration", may not survive force training.** Split 0,
  pretraining stage, DFT labels: TU ENCE on Energy-OOD 2.9 -> 0.79 with forces, while System-OOD goes
  the other way, 0.50 -> 2.1 [D]. One split, before fine-tuning: a warning, not a result.
- **Finding (iii), the collapse, happens after the checkpoint anyone would select** (epochs 1-3).

## 4. The five objections

### 4.1 "Mean-variance ensembles are one specific estimator"

Agree, but adding many estimators is not the answer. Keep the mean-variance ensemble as the expensive
reference and add the two options that a practitioner with *one* pretrained model has: a last-layer
estimate (LLPR) on a single fine-tuned model, and an ensemble fine-tuned from one shared parent
(P1 of `PLAN.md`). One limit to state in the paper: a variance head gives no covariance between
configurations, so it cannot be propagated to a barrier or a free energy; ensemble members can.

Tested and dropped: the difference between the pretrained and the fine-tuned prediction as a third,
multi-fidelity uncertainty term. PARC uses it to flag difficult electronic structure. In our data it
tells where the *pretrained* model is wrong (Spearman 0.46-0.66) but adds nothing to TU for the
*fine-tuned* model (partial correlation -0.04 to -0.01) [D].

### 4.2 "Other multi-fidelity strategies exist, such as training on a mixture"

For accuracy this is answered on our own dataset and architecture: sequential fine-tuning beats
joint multi-head training (65% vs 55% error reduction, Gardner et al.), and replay mainly buys
robustness (Tompa et al.). For **uncertainty** nobody seems to have looked. There is a testable reason to
expect a difference: the variance collapses because the network fits 5k CC labels almost exactly,
and replaying DFT data should prevent that. One arm is enough: multi-head replay from the existing parents.

### 4.3 "Replace high-fidelity labels with low-fidelity ones and watch accuracy and uncertainty"

This is the right central experiment, with one correction: the accuracy half is published (Gardner et
al., Fig. 3a and S4; Vinod & Zaspel). The uncertainty half is not, so it must be the point. The question
becomes sharp: **is the label mix that minimizes the error also the mix that gives trustworthy error bars?**

There is also a third way to spend a CC label: calibration. One scalar on TU, fitted to 50 CC labels *from
the target domain*, brings Energy-OOD ENCE from 2.97 to 1.05; the same scalar fitted on in-distribution
labels makes it worse (5.74) [D]. This holds for *one scalar*: Ho et al. report that an environment-dependent
calibration, fitted without target-domain labels, still transfers to unseen (Pt-doped) surfaces, so a calibration
of that kind must be tested before claiming that target-domain labels are needed. So the budget has three destinations: cheap labels, expensive
training labels, expensive calibration labels.

### 4.4 "Scientists need to see it in a simulation"

Agree, with a warning: "we simulate X at CC quality for less" is not new in December 2026. What is
missing is the error bar: predicted for an observable, checked against CC, and used to decide when to stop
buying labels. Two steps, in this order:

1. **Reaction barriers** (RDB7: DFT and CCSD(T)-F12 energies for 11,926 reactions, CC-BY). Thousands of
   observables, so "is the 68% interval right 68% of the time?" has a statistical answer; it is also the
   second dataset reviewers asked for. PARC is the accuracy reference and has no uncertainty.
2. **One free-energy profile** of a small reaction by enhanced sampling, with the CC reference obtained by
   reweighting a few hundred snapshots. One system, chosen with the co-authors who work on enhanced sampling.

### 4.5 "The comparison does not fix a computational budget"

This is the strongest objection, and it is correct. Measured costs for ANI-1ccx molecules of 14 atoms
(Vinod & Zaspel, 20 geometries): 40 s for our DFT label, 157 s for the CC composite, a ratio of 3.9. So the
LF->HF training set (50k + 5k) costs as much as **about 17,800 CC labels**, and we compared it with 5,000.

Estimate of what an equal-cost HF-only model would reach [D] (proxy: learning curve between HF-only at 5k CC
and the DFT ensemble at 50k labels scored on DFT, assuming both surfaces are equally hard to learn):

| MAE ratio, LF->HF / equal-cost HF-only | as published (5k CC) | cost ratio 3.9 | 10 | 100 |
|---|---|---|---|---|
| System-ID | 0.46 | 0.82 [0.78, 0.85] | 0.63 | 0.48 |
| System-OOD | 0.57 | 0.95 [0.88, 1.02] | 0.75 | 0.59 |
| Energy-ID | 0.44 | 0.84 [0.83, 0.86] | 0.62 | 0.46 |
| Energy-OOD | 0.60 | 0.81 [0.80, 0.83] | 0.71 | 0.61 |

- The "about twice as accurate" headline is the limit of free DFT labels. At the ANI-1ccx ratio the gain is
  15-20%, and not resolved on System-OOD. The TU ranking advantage on Energy-OOD vanishes (AUSE
  difference -0.000 [-0.011, +0.011]).
- In distribution, break-even is at a cost ratio of about 2.2-2.5: one energy-only DFT label is worth about 0.4 CC labels.
- The ratio is not a constant: converged local CC costs "about 1-2 orders of magnitude" more than hybrid
  DFT (Nagy, Chem. Sci. 2024), and it grows with size. **Report results as a function of the ratio**, never at one value.
- With forces the conclusion probably flips back. On split 0, members fine-tuned from force-trained
  parents have a CC validation RMSE of 4.2 (system) and 2.6 meV/atom (energy), against 18.8 and 8.7 from energy-only parents [D].

Testable now: 125k-179k CC labels sit unused in the training pool of each split.

## 5. Fix before running anything else

1. **Atomic reference energies in fine-tuning.** Our configs use `E0s: "average"`, which Tompa et al. advise
   against for MACE fine-tuning. Fine-tuning therefore starts at 56 (system) and 47 meV/atom (energy) on CC
   validation [D]; the same parents with a residual refit reach 23.7 and 15.7 on the ID test (ledger
   2026-11-07). The first epochs, the ones we select from, are spent repairing this. Parents are not affected.
   Control: repeat the fine-tuning with refitted references as new ids (~55 GPU-h for both energy-only designs).
2. **Noise in the force labels of the running campaign.** Kuryla et al. report 33.2 meV/A RMS error for the
   def2-TZVPP forces of ANI-1x. Our file agrees: 0.11% of 29,780 sampled configurations have a net force below 1 meV/A
   per atom, against 100% for the 6-31G* forces [D]. It is a caveat, not a reason to stop: the models are at
   ~93 meV/A validation RMSE, so noise is ~13% of their squared error, and switching to 6-31G* forces would
   add a 165 meV/A mismatch with the energies. Disclose it, and do not claim force accuracy near 33 meV/A.

## 6. The proposed paper

**Question.** Given a labelling budget, how should it be split between cheap labels, expensive training labels
and expensive calibration labels, so that both the predictions and their error bars can be trusted?

Working title: *Spending a coupled-cluster budget: accuracy and trustworthy error bars of multi-fidelity potentials.*

| Hypothesis | Fails if | Closest published work | What would be new |
|---|---|---|---|
| H1. The best mix for accuracy is not the best mix for uncertainty | ranking and calibration follow accuracy along equal-cost lines | Gardner; Vinod & Zaspel; Setinek (accuracy only) | uncertainty along the budget frontier |
| H2. Forces are what makes a cheap label worth buying, and they move where error bars fail | the energy-only picture persists with forces on five splits | Gardner; Messerly (accuracy only) | the effect on error bars |
| H3. Tens of target-domain CC labels repair the scale; replay delays the collapse | the scale varies too much inside the target domain, or replay changes nothing | Ho et al. (npj 2026); Bi et al. | after a change of fidelity, as a budget item |
| H4. The repaired error bars hold for barriers and one free energy, and tell when to stop | coverage of barrier intervals is wrong after rescaling | PARC; O'Neill; Stolte (no error bars) | validated error bars at CC level |

Every outcome is publishable. If H1 fails, the message is simple and useful: choose the mix for accuracy, then
spend a few dozen labels on calibration. The AU / EU decomposition becomes a diagnostic in the appendix.

## 7. Plan

GPU-hours are **estimates** scaled from the ledger (2026-09-25) and the campaign logs; measure each with a smoke
test. Five splits and ten members throughout.

| Phase | What | GPU-h | Gate at the end |
|---|---|---|---|
| **0. To ~10 Jan** | Campaign finishes evaluating split 0, including fine-tuning (already queued). Fine-tuning control with refitted references. | ~55 | **A.** Do findings (i)-(iii) hold with forces? If not, the energy-only results become the ablation |
| **1. January** | HF-only at 17,800 CC labels (equal cost at ratio 3.9), then 10,000 (ratio 10), both designs | ~450, then ~250 | **B.** Is LF->HF better at equal cost? Replaces the proxy of Section 4.5 |
| **2. Jan-Feb** | Grid with force-trained parents: DFT 5k / 15k / 50k x CC 0.5k / 1.5k / 5k / 15k. At one cell: replay, shared parent, disjoint CC geometries (P8a), last-layer estimator | ~1,300-1,800 | **C.** Does uncertainty follow accuracy at equal cost (H1)? |
| **3. March** | RDB7 barriers from one public foundation model, 100 to 9,500 reactions; coverage of barrier intervals | ~250-500 | **D.** Are observable-level error bars right (H4)? If not, stop here and say so |
| **4. April** | One free-energy profile, reweighted to CC | small; CC labels on CPU | — |
| **5. April-June** | Writing; JCTC first (unchanged) | — | submission |

- **Compute.** Phases 0-4 need ~2,300-3,100 GPU-h on top of the campaign. The Leonardo allocation had ~9,100 GPU-h left
  on 2026-11-08 and **expires on 2027-04-29**; the DGX alone cannot do this in time.
- **Fallback.** If gates B and C are unremarkable, submit forces + equal-cost baseline + recalibration to MLST or
  Digital Discovery in March. That is already a better paper than the ICLR one.
- **Main risk: time.** The three groups closest to this question could add uncertainty to existing data quickly.

## 8. Stop doing

- Learning-rate, beta-NLL and head-reset sweeps: done, enough.
- Multi-round acquisition (P7): a crowded area (a 2026 review covers 70+ studies) where kernels on pretrained
  features already beat committees.
- Leading with "aleatoric vs epistemic", or with "the ordering transfers, the scale does not".
- The second architecture (P5), until gate C. The `fw1` sensitivity arm beyond split 0.

## 9. Decisions for the user

| ID | Decision | Recommendation |
|---|---|---|
| N1 | Adopt this direction (budget + error bars) in place of the thesis of `PLAN.md` | yes |
| N2 | Use Leonardo for phases 1-3 | yes: the allocation expires and is mostly unused |
| N3 | Launch the reference-energy control and the 17,800-label HF-only runs now | yes: together ~500 GPU-h, and they decide the most |
| N4 | `fw1` arm on GPU 5 (split 0, started 2026-12-22, ~8 days) | let it finish, do not extend; stop it only if the GPU is needed for N3 |
| N5 | Campaign splits 1-4 | continue unchanged; it is the most valuable run |
| N6 | System for the free-energy demonstration, and a CC code (ORCA needs a licence accepted by a person; PySCF is open source; neither is installed) | choose with the co-authors by February |

## 10. Limits of this review

- The equal-cost table is a proxy, and its cost ratio comes from 20 molecules of one size. Phase 1 replaces it.
- The force results are one split, the pretraining stage, or validation logs.
- "Nobody has done this" means: not found in about 90 arXiv queries and more than 20 web searches on 2026-12-23. ChemRxiv blocks
  automated reading, so two relevant preprints there (10.26434/chemrxiv.15010153, multi-fidelity;
  10.26434/chemrxiv.15007217, fine-tuning for reactions in solution) were seen only as search snippets: read them by hand.

## 11. Reading list

In priority order; the first seven are enough to decide on the direction. Each group says how far the papers
were read for this review. Notes on nearly all of them: [`LITERATURE.md`](LITERATURE.md), Sections 1 and 5.

### Read fully, in this order

Read here: main text, except Tompa et al. (relevant sections only).

1. [Gardner et al., *Understanding multi-fidelity training of machine-learned force-fields*](https://arxiv.org/abs/2506.14963):
   our dataset and architecture. DFT x CC label grid (Fig. 3a), forces (Fig. 6), joint vs sequential training
   (Fig. 8), cost (Fig. S4).
2. [Vinod & Zaspel, *Improvise, Adapt, Overcome*](https://arxiv.org/abs/2606.02662): cost-matched comparison on
   ANI-1ccx; the cost ratio of 3.9 comes from Table ST3.
3. [Setinek et al., *Compute-optimal data scaling for neural surrogates via multi-fidelity training*](https://arxiv.org/abs/2610.17221):
   how to present results at a fixed budget.
4. [Schmid et al., *Towards Out-of-Distribution Uncertainty Quantification for MLIPs via Pre-Training*](https://arxiv.org/abs/2610.41801):
   the closest competitor.
5. [Tompa et al., *Fine-tuning MLIP foundation models: a systematic study using MACE*](https://arxiv.org/abs/2606.12704):
   the reference-energy problem (Fig. 4, Section 5 above) and practical recommendations.
6. [Kuryla et al., *How Accurate Are DFT Forces?*](https://arxiv.org/abs/2510.19774): errors in the ANI-1x forces
   used by the campaign.
7. [Wu et al., *Fast Reaction Energetics and Pathway Ranking at Coupled-Cluster Accuracy* (PARC)](https://arxiv.org/abs/2612.05372):
   the accuracy benchmark for the barrier study.

### Read the relevant parts

**Uncertainty.** Read here: parts of 8-11, abstracts of 12-13.

8. [Ho et al., *Flexible Uncertainty Calibration for MLIPs*](https://arxiv.org/abs/2510.00721): calibration that adapts
   to the atomic environment; qualifies our few-label result (Section 4.3).
9. [Bi et al., *Full-data accuracy with fewer labels*](https://arxiv.org/abs/2607.14486): last-layer uncertainty for fine-tuning.
10. [Schäfer et al., *How to Train a Shallow Ensemble*](https://arxiv.org/abs/2602.15747): which training keeps calibration.
11. [Mehdi et al., *Knowing when to trust machine-learned interatomic potentials* (PROBE)](https://arxiv.org/abs/2605.00640):
    a single-model alternative to ensembles.
12. [Kellner & Ceriotti, *Uncertainty quantification by direct propagation of shallow ensembles*](https://arxiv.org/abs/2402.16621):
    carrying uncertainty to an observable (already cited in the manuscript).
13. [Kellner et al., *Errors that matter*](https://arxiv.org/abs/2604.24607): the same idea, applied to liquids.

**Fine-tuning and simulation.** Read here: abstracts, plus targeted passages or keyword searches.

14. [Messerly et al., *Low-level forces and high-level energies are all you need*](https://arxiv.org/abs/2505.01590):
    the protocol of the forces campaign.
15. [Chtchelkatchev et al., *Adaptive fine-tuning of foundation models for crystal structure prediction*](https://arxiv.org/abs/2606.30870):
    ensembles from one pretrained model barely disagree (below 1 meV/atom).
16. [Li et al., *Revisiting delta-learning*](https://arxiv.org/abs/2612.23782): fine-tuned potentials judged by simulations.
17. [O'Neill et al., *Towards Routine Condensed Phase Simulations with Delta-Learned Coupled Cluster Accuracy*](https://arxiv.org/abs/2508.13391):
    liquid water.
18. [Stolte et al., *Aromatic Molecule Solvation in Liquid Water with Coupled Cluster Accuracy*](https://arxiv.org/abs/2607.13261):
    toluene in water.

**Data and cost.** Read here: only the dataset page of 19 and the cost passages of 20.

19. [Spiekermann et al., *High Accuracy Barrier Heights, Enthalpies, and Rate Coefficients for Chemical Reactions* (RDB7)](https://www.nature.com/articles/s41597-022-01529-6)
20. [Nagy, review of local CCSD(T) methods, Chem. Sci. 2024](https://doi.org/10.1039/d4sc04755a)

### The abstract is enough

- Context for the introduction: [Creed et al., six open questions in MLIP foundation models](https://arxiv.org/abs/2606.07327);
  [Chepkasov et al., active-learning review](https://arxiv.org/abs/2610.23776)
- Accuracy drives uncertainty quality: [Shuang et al.](https://arxiv.org/abs/2508.03405)
- Data selection with pretrained features: [Varga-Umbrich et al.](https://arxiv.org/abs/2605.03964)
- Evaluation beyond test error: [Sevi & Laulainen](https://arxiv.org/abs/2611.30066);
  [Hänseroth & Dreßler](https://arxiv.org/abs/2610.00585)
- CC forces becoming available: [Jin et al.](https://arxiv.org/abs/2612.29382)
- Other beyond-DFT potentials searched for error bars: [Do et al.](https://arxiv.org/abs/2609.21536);
  [Hložný et al.](https://arxiv.org/abs/2605.22601); [Shen et al.](https://arxiv.org/abs/2606.05127);
  [Chen et al.](https://arxiv.org/abs/2606.06848); [Ikeda et al.](https://arxiv.org/abs/2508.14306);
  [Li & Chan](https://arxiv.org/abs/2509.10967); [Zhu & Iyengar](https://arxiv.org/abs/2607.21779)

### To open by hand

ChemRxiv blocks automated reading; both look close to this topic (known only from search snippets).

- [Multi-fidelity machine learning interatomic potentials, October 2026](https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15010153/v1)
- [Data-efficient fine-tuning for reaction modelling, August 2026](https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15007217)
