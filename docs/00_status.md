# Project status

**Manuscript title:** Stable individual reliance on history-based priors in mice is inversely associated with sensory sensitivity

**Authors:** Hossein Omidi¹, Danial Mirzaee¹, Marzieh Ramezani Farani²*, Yun Suk Huh²* (¹ University of Tehran; ² Inha University; * corresponding)

**Data:** International Brain Laboratory (IBL) open data. Behaviour: 4,590 sessions after QC from 316 mice
(5,314 downloaded), 12 laboratories. Neural: 722 probes, 78,193 good units, 473 analysed sessions, 145 mice.

**Current stage:** final writing of the journal-neutral manuscript (`paper/`). All analyses are complete
(steps 01–14 plus the round-4 checks); no journal has been chosen.

---

## Completed

| Phase / step | What was done | Key result |
|---|---|---|
| **0. Setup** | Topic, datasets, question, Kaggle and GitHub (`docs/01`–`docs/05`) | Question chosen: individual differences in prior updating. Data: IBL |
| **1. Behavioural data** (step 01) | Download of about 5,700 sessions from S3 | 5,314 sessions downloaded; 439 not publicly available |
| **2.1 Pilot** (step 01) | Delta-rule model, split-half reliability | Action kernel wins in 98% of mice; α ≈ 0.26 (about 3–4 trials); reliability 0.65 |
| **2.2 Model family** (step 02) | 6 models, CV, recovery | Hybrid models (choice + stimulus) are best; 313 of 316 mice use a prior; parameter recovery 0.73–0.98 |
| **2.3 Genotype and data volume** (step 03) | Autism-model mice separated, win+lose model, 4 matched sessions | Prior weight is stable (0.76–0.87), speed less so (0.43–0.66). Genotype differences vanish with matched data |
| **3. Continuous or discrete** (step 03) | Dip test and GMM | A continuum; apparent bimodality is artefactual |
| **4. Neural extraction** (step 04) | Pre- and post-stimulus spike counts, 257 GB → 65 MB | 78,193 good units in 269 regions |
| **4. Prior decoding** (step 05) | Cross-validated ridge, 100 model-simulated pseudo-sessions | Replicates Findling 2025 under the model null |
| **5. Between-mouse link** (step 05) | Behavioural parameter vs neural measure (144 mice) | Null, because neural test–retest reliability is ≈ 0 |
| **5. Trial-level coupling** (step 06) | Neural prior in the choice model beyond behaviour | Positive; two artefacts (previous trial, CV folds) found and fixed |
| **6. Robustness** (step 07) | Leave-one-lab-out, bootstrap dip test, power, coupling by contrast | Reliability independent of laboratory; unimodal distributions; "low > high contrast" not confirmed |
| **8.1 Figures v1** (step 08) | First figure set | Superseded |

## Revisions after internal review (steps 09–14)

| Step | Work | Key result |
|---|---|---|
| 09 Behaviour | Noise ceiling, unbiased trials, covariates, early/late, continuous h, model identity, clustering | Prior weight is a stable trait distinct from choice repetition; speed is harder to measure; inverse relation with sensory sensitivity (new) |
| 10 Genotype | Matched training history, CIs, permutation, FDR | No effect survives FDR; low power; reported as a methodological caution (supplement) |
| 11 Neural | 200 pseudo-sessions, permutation null, fold-wise α, 3 previous trials and win+lose, within-session reliability | Regional map depends on the null (23 vs 1 Beryl regions, one-sided; 8 vs 1 with the two-sided tests of the paper); within-session reliability 0.17 |
| 12 Movements | Whisker, pupil, wheel, licks; in the choice model and removed from neurons | Encoding and coupling roughly halve but remain significant (ΔP ≈ 2%) |
| 13 Misspecification | Synthetic null, saturated base, cross-validated selection, null diagnostics, raw R² | Coupling passes all three tests; the model null is miscalibrated; strictest encoding test: only MB |
| 14 Sensitivity and coupling | Logit/probit sensitivity, cross-split; saturated base + movement removal; fold diagnostics | ρ = −0.35 (logit), cross-split −0.33; coupling 0.53 (p = 8e−5); only MB passes FDR; negative coupling = decoder sign instability |
| Round 4 checks | Ideal-observer scaling, logit covariate, midbrain nuclei (`scripts/29_round4_checks.py`) | Mouse slope (−0.11) steeper than ideal observers analysed with the mouse pipeline (+0.06 to −0.07); MB signal mainly from APN and SNr |
| Final-writing checks | Weight-rate bootstrap (`scripts/30_ratio_bootstrap.py`); leave-one-lab-out sensitivity relation (`scripts/31_lolo_sensitivity.py`) | Gap narrows but remains for win+lose (0.15 [0.00, 0.33]); sensitivity ρ −0.28 to −0.38 with each lab left out |
| Review round 5 checks | Prior users by CV, error-trace parameters, sensitivity vs every model's weight, coupling under permutation-null selection, midbrain FDR and CV tests, sample flow (`scripts/32_review_checks.py`); synthetic-decoder correlation check (`scripts/33_synthetic_rho_check.py`); outputs in `results/review/` | CV prior users 207/207; decodable 130 sessions; coupling stronger with the permutation null (0.70); synthetic-null adjustment changes nothing (0.55); midbrain CV-selected p = 0.06 (claims tempered) |
| Step 15 and cross-fit (primary coupling) | Genotype with a stable seed; cross-fitted coupling decoder (`notebooks/15_round6_review.ipynb`, `results/step15/`); decoder decomposition (`scripts/34_crossfit_decomposition.py`, Table S4); `32`/`33` rerun on the cross-fitted decoder | Genotype unchanged (min q 0.35). Coupling: base − synthetic 0.62 (p = 2e−5); strictest 0.32 (p = 0.014); 0% contrast n.s.; permutation-null selection strictest 0.25 (p = 0.11); no Cosmos division passes. Decrease reflects a weaker decoder, not leakage. Midbrain coupling claim removed |
| Step 16 (supervisor review) | Unbiased-trial win+lose and win-stay / lose-shift (`35`); null calibration, matched-donor null, first-half selection with second-half coupling (`36`, `37`); `notebooks/16_supervisor_review.ipynb` | Done. Reward-history weight on unbiased trials 1.20 vs 1.32 in blocks (ρ = 0.55 across mice); sensitivity relation survives controlling for it (partial −0.28). Model-based null false-positive rate 8.4%, permutation 5.5%. Coupling before movement removal significant under every selection, incl. first-half selection; after removal significant only with the model-based selection. Applied to the text (title, abstract, Results, Discussion, Methods, Supplementary Notes 2–3, Table S5) |

Full details of every step, including withdrawn claims: `docs/results_log.md`.

## Manuscript

| Item | State |
|---|---|
| `paper/main.tex` + `paper/sections/` | Full journal-neutral draft: Abstract, Introduction, Results, Discussion, Methods, figure captions |
| `paper/supplement.tex` | Tables S1–S4, Supplementary Note 1, Figs S1–S2 |
| `paper/refs.bib` | 45 references; DOIs and bibliographic data checked against Crossref |
| Figures | `figures/` (built by `scripts/28_figures_v4.py`) |
| Project report | `reports/project_report.pdf` (version 8: null calibration, ideal observers through the mouse pipeline, code and statistical reviews, Science Advances version; figures at print size) |

## Next

| Task | Notes |
|---|---|
| Final writing pass | Done for all sections, figure captions and the supplement (2026-12-16; see `docs/results_log.md`). Figure labels harmonised with the text |
| Preprint | Optional, before choosing a journal |
| Journal | To be chosen later; the manuscript is kept journal-neutral |
