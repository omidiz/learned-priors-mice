# Manuscript outline (draft 1)

> Historical planning note, written after step 06. Several claims below were later revised or withdrawn
> (see `results_log.md`); the current manuscript is in `paper/`.

## Working title
**How much, not how fast: stable individual differences in prior use across 300 mice, and their brain-wide neural signatures**

Alternative: *Individual differences in prior-guided decisions in mice are stable traits, but single-session brain-wide recordings cannot resolve them*

## Dissemination
Journal-neutral manuscript; a journal is chosen later.

## Abstract (draft)
Animals combine sensory evidence with expectations learned from recent history, but whether individuals differ
stably in how they use such priors, and how this relates to neural activity, is unclear. We analysed
~5,300 sessions from 316 mice in 12 laboratories performing the International Brain Laboratory (IBL) visual
decision task with uncued changes in stimulus probability, and 78,193 neurons from 473 brain-wide Neuropixels
sessions. A family of cross-validated models showed that nearly all mice (313/316) use a prior, mostly built from
their own choice history, with hybrid models of choice history and stimulus-based block inference outperforming
single-process models. Individual differences were stable: the *weight* given to the prior was highly reliable
across sessions (split-half Spearman–Brown 0.76–0.87; 0.63–0.75 with only four sessions), whereas the *speed* of
updating was only moderately reliable (0.43–0.66). Variation formed a continuum rather than discrete strategy types.
Apparent differences between autism-model lines and controls disappeared once the amount of training was matched,
showing that training history can mimic genotype effects. The subjective prior was decodable from pre-stimulus
activity across all major brain divisions, replicating brain-wide prior encoding. Trial by trial, the neurally decoded
prior predicted choices beyond the animal's own behavioural model, most strongly when the stimulus was weak.
However, single-session neural measures of prior encoding had no test–retest reliability within a mouse, which bounds
any between-animal brain–behaviour correlation near zero. Prior use is thus a stable behavioural trait whose neural
basis is expressed trial by trial, but resolving individual differences neurally will require repeated recordings
from the same circuits.

## Results (sections → evidence in the repo)
| # | Section | Evidence | Figure |
|---|---|---|---|
| 1 | Task, data and a family of prior-updating models | `results/step02` (model comparison, CV), `docs/05_pipeline.md` | Fig 1 |
| 2 | Models are identifiable (parameter and model recovery) | `results/step02/recovery.csv`, `results/step03/winlose` | Fig 1 / Supp |
| 3 | Prior weight is a stable trait; updating speed is less stable | `results/step03/summary/summary_models_wt*.txt` | Fig 2 |
| 4 | A continuum, not discrete strategies | `results/step03/summary/summary_groups*.txt` (dip tests) | Fig 2 |
| 5 | Training amount can mimic genotype effects | `results/step03/summary/group_comparison*.csv` | Fig 3 |
| 6 | The subjective prior is encoded brain-wide | `results/step05`, `results/step06/region_prior_encoding_*.csv` | Fig 4 |
| 7 | Trial-by-trial: the neural prior predicts choices beyond behaviour | `results/step06/summary_coupling.txt` | Fig 5 |
| 8 | Between-mouse brain–behaviour links are bounded by neural reliability | `docs/results_log.md` (test–retest), `results/step05` | Fig 6 |

## Methods points to report (pitfalls found during the work)
- Contiguous-fold cross-validation creates fold-wise offsets in decoder predictions that produce *spurious negative*
  choice coupling (Stouffer z ≈ −6); fold indicators remove it.
- Pre-stimulus activity encodes the previous trial; it must be controlled when testing prior–choice coupling.
- The "best-decoded learning rate" is biased toward slow traces by neural drift; switch-aligned measures are drift-robust.
- Revision folders (`#date#`) on the public IBL S3 bucket must be URL-encoded.

## Remaining analyses (phase 6, robustness)
1. Leave-one-lab-out reliability of prior weight and speed.
2. Parametric-bootstrap dip test (unimodal null) for the continuum claim; handle parameters at grid bounds.
3. Power analysis for the between-mouse test given the measured reliabilities (disattenuation).
4. Trial coupling: restrict to zero-contrast trials; add the previous-trial stimulus; control for movement
   (wheel quiescence) to separate prior from motor preparation.
5. Figure script that builds Figs 1–6 from the CSVs.

## Writing plan
Methods → Results → Figures → Introduction → Discussion → Abstract (final).
