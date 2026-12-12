# Agent guide: RPS @ NeurIPS 2026 oral talk

Self-contained folder for the 10-minute talk (since 2026-12-05; it was a 20-minute oral) of *Multi-Fidelity Transfer Learning Reshapes
Uncertainty Quantification in Atomistic Models* (Tolloso, Bacciu, Bonati) at the Representations
for the Physical Sciences (RPS) workshop, NeurIPS 2026. The talk follows the full (ICLR 2027
submission) paper's Figs. 2–6, so "paper" below and the `iclr27` paths refer to that paper. Everything needed to present,
edit and rebuild the talk is here; the only inputs from outside are the paper's figure code
(read-only, for `data/`) and the paper's Fig. 1 PDF (for `assets/`). The parent
`../CLAUDE.md` rules still apply (ledger, no claims without provenance, do not touch
`papers/`). `README.md` is the short user-facing version of this file.

## What it is

- reveal.js deck (`index.html`), 1600 x 900, 13 main slides timed to 8:55 (removed 2026-12-12 by the user: slide 8 "What makes a good error bar?" and the Fig. 2 teaser "Pretraining improves ranking, not always calibration"), then a "More results"
  section (the former 20-minute result slides, untimed) and 6 backup slides.
- Goal of the 10-minute version (user, 2026-12-05): catch attention and bring people to the poster.
  Concepts are introduced one per slide (user: fewer concepts per slide; fidelities early) so
  experts get curious and newcomers can follow; only one
  result is shown since 2026-12-12 (teaser: active-learning gain, Fig. 6a; the Fig. 2 ranking/calibration teaser was removed); the rest is for the poster, spare time or questions.
- Intro revised 2026-12-06 (user): no dataset sizes in the main slides (technical detail for the
  poster); fidelities as "the model learns from simulations, low or high fidelity"; ranking and
  calibration first as the ideal (error bar = error), ranking as "often a good start" (sorting by error bar sorts the errors); AU/EU first
  with their classical definitions in a 1-D toy, then the variance decomposition as theory only (the ensemble practice
  slide was dropped as too technical on 2026-12-10; the ensemble is named in the footnote); both shifts on
  one slide; the motivating acquisition questions before the results.
- Titles are hooks (user, 2026-12-10): each intro title is the sentence the speaker starts from, no subtitle
  (folded into the title); questions mark the turning points (7 wish, 8 good error bar, 9 sources, 10 shifts,
  11 acquisition), so the audience notices the change of slide and the story reads as a chain of questions.
  The teaser keeps "finding as title" without subtitle (user removed them 2026-12-12; slide 12 titled "Data selection cycle").
- Result slides redraw paper Figs. 2–6 live with D3 (`js/plots.js`) from exported numbers
  (`data/paper_figures.js`), animated step by step.
- Structure and wording follow the author's PhD-review deck (`PhD_Year2_Tolloso_v5`, pages
  10–17): finding as title, RQ as plain-language question, RQ tracker, numbered findings
  (teal = good news, orange = caveat), conclusion box (no "So:" label since 2026-12-12, user), encoding footer. Keep that pattern.
- No build step: edit `index.html` / `js/plots.js` / `css/theme.css` and reload the browser.
  It runs from `file://` (data are a `.js` file, not fetched), offline, any modern browser.

## Map

| Path | Role |
|---|---|
| `index.html` | slides: text, speaker notes (`<aside class="notes">`), `data-timing`, fragments, figure slots |
| `js/plots.js` | `FIGS.<name>` = one animated figure: `{w, h, build(svg) -> [step0, step1, ...]}`; `Figure` controller |
| `css/theme.css` | typography, palette, layout classes (`.result`, `.findings`, `.fd`, `.so`, `.foot`, `.rq-track`, `.card`, `.unc-card`) |
| `data/paper_figures.{json,js}` | every plotted value (JSON readable copy; JS = `window.PAPER_DATA`) |
| `assets/mve_box.png`, `assets/training.png` | crops of the paper's Fig. 1 |
| `assets/qr_code.svg` | QR to the paper, https://arxiv.org/pdf/2610.35560 (user 2026-12-13; was the code repository) |
| `assets/paper_figs/*.png` | appendix figures for backup slides, copied from `../papers/iclr27/figures/out/` |
| `lib/` | vendored: reveal.js 5.2.1 (+ notes, zoom, math plugins), D3 7.9.0, KaTeX 0.16.11, Inter + Source Serif 4 fonts |
| `scripts/extract_data.py` | regenerates `data/` (mace env) |
| `scripts/make_assets.py` | regenerates Fig. 1 crops + QR (tool env) |
| `scripts/export_pdf.py` | writes `slides.pdf`, every slide in final state, and `slides_main.pdf`, the timed main slides only (tool env) |
| `scripts/screenshots.py` | first/final screenshots of every slide + contact sheets (tool env) |
| `slides.pdf` | static fallback for uploads; regenerate after every change |
| `slides_main.pdf` | main slides only (title → poster, no "More results", no backup; user 2026-12-12); written with `slides.pdf` |

## Environments

- **mace env** (`conda activate mace`): only for `scripts/extract_data.py`; it imports
  `uq` and the paper figure modules. CPU, ~1 min.
- **tool env**: a separate venv kept outside the repo, with `pymupdf qrcode pillow playwright`
  and Playwright's Chromium. Never install these into the mace env. Create it on a disk
  with space (the root disk of this machine is nearly full; put the venv and the browsers
  on `/raid`):
  ```bash
  python -m venv <tools>/venv && <tools>/venv/bin/pip install pymupdf qrcode pillow playwright
  PLAYWRIGHT_BROWSERS_PATH=<tools>/browsers <tools>/venv/bin/playwright install chromium
  ```
  Always export `PLAYWRIGHT_BROWSERS_PATH=<tools>/browsers` when running the Playwright
  scripts. WebKit cannot run on this machine (missing system libraries, no root), so
  Safari behaviour is untested. There is no Node.js; nothing here needs it.

## Rebuild from scratch

```bash
conda activate mace
python talk/scripts/extract_data.py                       # data/  (needs the evaluation caches, see below)
<tools>/venv/bin/python talk/scripts/make_assets.py       # assets/mve_box.png, training.png, qr_code.svg
cp papers/iclr27/figures/out/{figA_reliability_energy,figA_recalibration,figA_eu_au_ratio,figA_acquisition_id,figA_train_curves}.png talk/assets/paper_figs/
PLAYWRIGHT_BROWSERS_PATH=<tools>/browsers <tools>/venv/bin/python talk/scripts/export_pdf.py
PLAYWRIGHT_BROWSERS_PATH=<tools>/browsers <tools>/venv/bin/python talk/scripts/screenshots.py /tmp/talk-shots
```

Library downloads (only if `lib/` is lost), from jsdelivr:
`reveal.js@5.2.1/dist/{reveal.css,reveal.js,reset.css}` and `plugin/{notes,math,zoom}/*.js`;
`d3@7.9.0/dist/d3.min.js`; `katex@0.16.11/dist/{katex.min.js,katex.min.css,contrib/auto-render.min.js}`
plus every `fonts/*.woff2` referenced in `katex.min.css`;
`@fontsource/inter@5.1.0/files/inter-latin-{300,400,500,600,700,800}-normal.woff2` and
`-400-italic`, `-500-italic`; `@fontsource/source-serif-4@5.1.0/files/source-serif-4-latin-{600,700}-normal.woff2`
(saved as `lib/fonts/inter-<w>.woff2`, `inter-<w>i.woff2`, `source-serif-<w>.woff2`).

## Data provenance (`scripts/extract_data.py`)

- Imports read-only from `../papers/iclr27/figures/`: `common.py` (final metrics, intervals),
  `epoch_data.py` (per-epoch series), `fig5_decomposition.phased_ema`,
  `fig6_acquisition.{gain_rows, selected_quantiles}`. Same statistics as the paper: five
  splits, ten members, training-support filter, no trim, 95% Student-t (df = 4), geometric
  means and log-space intervals for RMSE and ENCE, EMA smoothing (restarted at epoch 300 for
  Fig. 4). Do not reimplement statistics in JS; the browser only draws.
- Inputs: per-split caches under `experiments/<id>/evaluation/split_<s>/` (reliability raw
  CSVs, epoch-quality CSVs, `epoch_predictions_cc_test_ood.npz`) and
  `runs/active-learning/ani1x-energy/` (Fig. 6). If one is missing, the paper figures fail
  the same way; report the gap, never fill it.
- Output keys: `final[test][protocol] = {RMSE: [c, lo, hi], AUSE: {AU|EU|TU: [c, lo, hi]}, ENCE: {...}}`;
  `decomposition[system|energy][train|id|ood][AUSE|ENCE][signal] = {epoch, mean, lo, hi}` (epochs 0–395, fine-tuning ≥ 300);
  `hf_dynamics[kind][protocol][metric][signal]` (HF-stage epochs); `acquisition.gains[protocol][signal] = {mean, lo, hi, splits}`,
  `acquisition.quantiles = {bins, random, <protocol>: {signal: fractions}}`; `meta` (commit, splits, filter).
- Verified on 2026-10-28 against `results/tables/iclr27_main_text_numbers.txt` (ledger entry
  "2026-09-23 ICLR27 main-text numbers"): identical to all printed digits. After re-running,
  spot-check again (e.g. Energy-OOD LF→HF TU ENCE 2.969 [2.079, 4.240]; System-ID HF-only
  RMSE 35.899; LF→HF EU acquisition gain 2.497 [1.889, 3.106]).

## Numbers quoted in slide text and notes

Only these, all from the ledger table above; any new number needs a ledger source.

| Quote | Source line(s) in `iclr27_main_text_numbers.txt` |
|---|---|
| 50k DFT / 5k CC training configurations per split (extra slide E5 only) | paper Sec. 3 (data) |
| TU ENCE ID→OOD ≈4× (HF-only), ≈7× (LF→HF); plot labels ×3.7 / ×7.0 computed from `data/` | Energy-ID/OOD TU ENCE: 0.444→1.637, 0.427→2.969 |
| AU ENCE ≈80 / 200 after 100 fine-tuning epochs vs ≈14 / 70 after 300 from scratch | HF-stage dynamics: 81.909, 207.071 vs 13.640, 72.040 |
| AU ~100× worse (error bars far too small) | LF→HF fine-tuning AU ENCE, e.g. id 0.210→67.2, ood 3.4→207 (paper: "two orders of magnitude") |
| From scratch EU beats AU; pretrained, the three signals agree (slide 12, no number on the slide) | ledger: paired gain EU−AU 0.796 ± 0.545 (HF-only) / 0.182 ± 0.226 (LF→HF) meV/atom |
| Acquisition gain 2.3–2.5 vs 0.8–1.6 meV/atom | AU/EU/TU gains 2.316/2.497/2.347 vs 0.807/1.603/1.140 |
| RMSE before acquisition ≈59 vs ≈75 meV/atom | rmse_before 58.940 vs 75.485 |
| Slide 12 plot labels "starting error: 15.6 / 7.9" (meV/atom; user 2026-12-12: in-distribution error of the starting models, inside the plot at the bottom) from `data/` (`final["Energy-ID"][p].RMSE[0]`) | Fig. 2 Energy-ID RMSE 15.595 / 7.854 |

Wording deliberately differs from the PhD deck where the data disagree: "Pretraining gives a
larger gain" (not "doubles": EU ratio is 1.6×); "ranking settles during training" (not
"within a few dozen epochs": HF-only levels off later).

## How animation works

- Figure slot: `<div class="d3fig" data-fig="NAME" style="width: ...">`. `Figure.goto(n, anim)`
  rebuilds the SVG and replays steps 0..n instantly, or animates only step n when advancing
  by one. Step 0 plays when the slide opens.
- Step k plays when the k-th `<span class="fragment step" data-fragment-index="i">` of the
  slide becomes visible (count of visible `.step` spans; their index only sets the click).
  Put the step span and the finding it illustrates on the same `data-fragment-index`.
  Fragments that are not `.step` (findings, So box) never trigger plot steps.
- Style rules (user, 2026-12-12; replaced a short-lived title-first version): the first animation of every
  slide plays with the title on entry (no click before it), and on slides with numbered findings item 1 is
  visible from the start (never a fragment). When item 1 belongs to a figure step k, the figure slot carries
  `data-fold="k"` (+ `data-fold-delays` in ms): steps 0..k play chained on entry and later steps shift down
  (`Figure.rebuild` in `js/plots.js`). Used on slides 13 (`final_short`), 21 (`rankcal`), 22
  (`decomposition`), 25 (`acquisition`).
- Keys: `S` speaker view (notes + pacing), `R` replay current plot animation, `F` full screen.
- Print/PDF (`?print-pdf`): every figure is drawn in its final state (`Figure.last()`).
- The title slide carries a `.pdf-only` link to the online deck (matteotolloso.github.io/talks/uqmf), shown only in print/PDF.
- Epoch sweeps clip each panel to the current epoch (`sweepPanel`/`sweeper`) and show a live
  "epoch N" label; focus steps dim other panels (`DIM` = 0.14) or other signals.

### Figure catalogue (`js/plots.js`)

| Name | Paper | viewBox | Steps |
|---|---|---|---|
| `final` | Fig. 2 | 900 x 640 | 0 RMSE · 1 AUSE · 2 EU only (others dimmed) · 3 ENCE (+ dashed box on Energy-OOD TU) |
| `rankcal` | Fig. 3 | 900 x 620 | 0 system ID points · 1 system ID→OOD travel · 2 energy ID + travel · 3 TU only + ×ratio labels |
| `decomposition` | Fig. 4 (3 x 2, paper layout) | 900 x 760 | 0 pretraining sweep · 1 fine-tuning sweep · 2 focus a,b · 3 c,e · 4 d,f · 5 d,f AU · 6 d,f EU · 7 all |
| `hfstage` | Fig. 5 | 900 x 700 | 0 ranking row sweep · 1 calibration row sweep |
| `acquisition` | Fig. 6 | 900 x 620 | 0 HF-only gains · 1 LF→HF gains · 2 histograms + legend |
| `pes_model` | schematic | 940 x 340 | 0 formaldehyde with (x_i, y_i) labels → model → E "energy of the specific configuration" |
| `forces` | schematic | 760 x 520 | one static step: molecule with force arrows + "force" label and one full period of MD trails (two vibration modes) |
| `fidelity` | schematic | 1320 x 500 | 0 configuration → low-fidelity box (accuracy/cost meters) → E_LF → training data (curves from E_LF and E_HF join one straight arrow into the box, 2026-12-12) · 1 high-fidelity path |
| `failure` | schematic | 960 x 600 | 0 reference + training data · 1 model curve · 2 trajectory into spurious minimum + error |
| `wish` (`wish_band`) | schematic | 960 x 600 | 0 error band grows away from data · 1 error bar vs error at the spurious minimum (`wish_band`, slide 7: step 0 only) |
| `jobs` | schematic | 960 x 600 | 0 seven predictions, error bar = error, drawn at once, no text labels · 1 error bars shrink to 0.38x (too small) but keep the order; sorted by error bar, errors sorted too |
| `sources` | schematic | 960 x 560 | 0 1-D data with a gap and a noisy region + one prediction · 1 EU band "lack of knowledge" · 2 AU band "inherent randomness" (no ensemble yet) |
| `shift_system`, `shift_energy` | schematic | 680 x 360 | 0 training vs new molecules / low vs high energy |
| `shifts` | schematic | 1420 x 370 | 0 `shift_system` · 1 `shift_energy` beside it |
| `sources_eu` | schematic | 960 x 560 | slide 8: 0 `sources` steps 0+1 (data, then EU band) · 1 AU band |
| `ensemble_dec` | schematic | 920 x 470 | unused since 2026-12-10 (former slide 10). `ensemble` in decomposition order: 0 empty axis · 1 members + AU · 2 EU · 3 TU |
| `acquisition_a` | Fig. 6a | 500 x 620 | `acquisition` panel a only, AU and EU means only (no TU, no split dots, no intervals; "starting error:" Energy-ID RMSE of each recipe inside the plot, bottom, user 2026-12-12): 0 HF-only gains · 1 LF→HF gains |
| `final_short` | Fig. 2 | 900 x 640 | `final` steps 0, 1, 3 (no EU focus) |
| `metrics` | schematic | 1460 x 470 | 0 sparsification + AUSE area · 1 reliability diagram |
| `ensemble` | schematic | 920 x 470 | 0 members · 1 EU · 2 AU · 3 TU mixture |
| `mini2`…`mini6` | Figs. 2–6, reduced | 460 x 230 | slide 11 boxes; `miniN` plays at step N−2 (box 1 on entry): 2 TU AUSE on four test sets · 3 TU ID→OOD travel, both shifts · 4 LF→HF Energy-OOD ENCE AU/EU/TU sweep 0–399 · 5 Energy-OOD AU ENCE on accurate labels, both recipes, sweep · 6 acquisition gains |
| `mechanism` | schematic | 860 x 620 | 0 train error + AU · 1 unseen error · 2 gap "error bars too small" |

Schematics use synthetic, seeded numbers and must stay labelled as illustration/schematic on
the slide. Plot styling follows `../papers/iclr27/figures/common.py`: protocol colours
HF-only `#009099`, LF→HF `#c0443d`; signals AU circle/dashed, EU square/dotted, TU
diamond/solid; split colours system `#6f4e9c`, energy `#a6761d`; AU/EU faded (0.35) in
calibration panels; RMSE and ENCE on log axes; plot fonts 19–21 px in a 900-unit viewBox.

### Slide catalogue (`index.html`)

Main slides (timed, sum 535 s since the ranking/calibration slide and the Fig. 2 teaser were removed on 2026-12-12):

| # | Title | Timing s | Figure / clicks |
|---|---|---|---|
| 1 | Title (dark), "Multi-Fidelity" and "Uncertainty Quantification" highlighted | 15 | — |
| 2 | Atoms in, energy out | 30 | `pes_model`, no clicks |
| 3 | The slope of the energy moves the atoms (F = −∇E) | 30 | `forces`, static (user 2026-12-12: forces, MD trails and both points shown together) |
| 4 | Learning from simulations: cheap or accurate (LF/HF) | 40 | `fidelity`; click 1 HF path |
| 5 | Best of both: pretrain cheap, fine-tune accurate | 30 | training.png; two steps, no LF→HF/HF-only box |
| 6 | When the model is wrong, nothing warns us | 30 | `failure`, static (user 2026-12-11: final state shown directly, no clicks) |
| 7 | What if the model told us its own error? | 30 | `wish_band`, no clicks |
| 8 | Where does uncertainty come from? (classical EU, AU; then law of total variance, TU = AU + EU; no "Theory:" label, user 2026-12-12) | 60 | `sources_eu`: content click shows data + EU band + EU point together; clicks 1 AU, 2 formula |
| 9 | What does "far from the data" mean? (two shifts) | 45 | `shifts`; click 1 energy shift |
| 10 | What to compute next, and at which fidelity? ("Efficient active learning?" in teal below the diagram, user 2026-12-13; starting question: can the two parts, EU and AU, guide the two choices, which configuration and which fidelity; the advertisement, user 2026-12-10; no generic active-learning loop) | 50 | inline SVG diagram, no clicks (HF-only / LF→HF are drawn on slide 11 and defined in the footer of slide 12) |
| 11 | Experimental setting (recap; title and questions 1, 2, 4 by the user 2026-12-12, user 2026-12-11: one box per paper result figure, open question + reduced animation; questions must not spoil the results and must be clear to an audience that half-forgot the intro; no "RQ · Fig." tags; replaced a timeline/explanation version the user found confusing) | 60 | boxes 3 + 2, `mini2`…`mini6`; box 1 on entry, clicks 1–4 boxes 2–5 |
| 12 | Teaser: pretrained uncertainty picks better new data (paper Fig. 6a; replaced the `hfstage` teaser 2026-12-10, user prefers active learning; 2026-12-11 point 1 = from scratch EU beats AU, "a sign the model needs more data"; 2026-12-12 takeaways by the user, shortened: 1 "Less data seen: EU flags what is missing", 2 "More cheap data seen: better selection" (pretrained gains more, from a lower error)) | 75 | `acquisition_a`; item 1 EU-beats-AU (HF-only) visible on entry; clicks 1 LF→HF gains + "signals agree, gain more", 2 conclusion |
| 13 | More at the poster (dark, QR to arXiv with caption "Paper: arXiv 2610.35560") | 40 | — |

Then "More results" (dark divider) with the former slides E3–E12 (metrics, model and
decomposition, setup, RQ1–RQ4, mechanism, take-home; notes marked `[extra]`, no
`data-timing`), then Backup: reliability (energy), recalibration, EU/AU ratio, acquisition ID,
training curves, scope.

Main-slide `data-timing` must sum to 600 (currently 535, see above); speaker notes of the main slides carry
`[m:ss → m:ss]` cumulative cues that must match the timings.

## Style rules

- Chrome: titles Source Serif 700 (52 px h2), body Inter; ink `#1f2d33`, teal `#13897d`,
  orange `#e05a2b`, card `#e9f1f0`, dark slides `#0f2a33`. Plot colours stay the paper's.
- Result slide skeleton: `h2` finding · `p.sub` "RQn · question" · `.rq-track` (current `on`) ·
  `.result` grid (figure 880 px | findings) · `.fd` items (`.n` teal, `.n.bad` orange) ·
  `.so` box (conclusion sentence, no "So:" label; "In practice:" kept on the mechanism extra) · `.foot` encoding line.
- Footers (`.foot`) are hidden on every slide since 2026-12-13 (user: no gray text below the slides; CSS rule in `theme.css`, the text stays in `index.html`). Do not add visible footers.
- Keep slides full: no slide should open nearly empty. Figures show axes and first data on
  entry; text appears in sync with clicks.
- After any layout change, run `scripts/screenshots.py` and look at every sheet: no text
  overlaps (legends vs labels, takeaways vs axis labels), nothing cut at the bottom, and the
  final state of each slide fits. Then regenerate `slides.pdf` (and `slides_main.pdf`).

## Known caveats

- The paper's Fig. 1 shows the epistemic term with 1/(M−1); code and slides use 1/M. Only
  the MVE and training crops of Fig. 1 are used, not its equation.
- Safari untested (no WebKit here); recommend presenting from Chrome/Firefox.
- The folder is untracked; commit only when the user asks (it is ~5 MB incl. `lib/`).
