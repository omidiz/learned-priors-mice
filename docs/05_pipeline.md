# Project pipeline (original analysis plan)

> This is the analysis plan written before the main results were seen. Some planned script names differ from
> the scripts that were eventually written; the steps actually run, and their outcomes, are listed in
> `00_status.md` and `results_log.md`.

**Working title (at the time):** Individual differences in prior-updating speed in mice and their brain-wide
neural correlates

**Data:** International Brain Laboratory (IBL); behavioural data from all sessions with prior blocks, plus the
Brain-Wide Map (Neuropixels)

**Environment:** code is written in GitHub, run in Kaggle notebooks, and the short summary (`summary.txt`) is
used to interpret each step.

```mermaid
flowchart TD
    P0[Phase 0: setup and analysis plan] --> P1[Phase 1: behavioural data]
    P1 --> P2[Phase 2: behavioural modelling and reliability - Q1]
    P2 -->|Gate 1: sufficient reliability?| P3[Phase 3: typology of mice - Q2]
    P2 --> P4[Phase 4: neural data and measures]
    P4 --> P5[Phase 5: brain-behaviour link - Q3]
    P3 --> P6[Phase 6: robustness and reproducibility]
    P5 --> P6
    P6 --> P7[Phase 7: theoretical model - optional]
    P6 --> P8[Phase 8: figures, writing, submission]
    P7 --> P8
```

---

## Phase 0: setup ✅
| Task | Status |
|---|---|
| Topic, question and gap (`docs/01` to `docs/03`) | ✅ |
| Repository structure, Kaggle notebook, guide (`docs/04`) | ✅ |
| **Registered analysis plan:** hypotheses, criteria and thresholds fixed before seeing the final results (this document) | ✅ |
| IBL account and Kaggle secrets | ✅ |

---

## Phase 1: behavioural data ✅
- **Script:** `scripts/01_download_trials.py`
- **Input:** IBL cache tables (about 5,700 biased/ephys sessions from about 370 mice)
- **Output:** `all_trials.parquet` (about 4 million trials) and `sessions.csv`
- After the run, save the output as a **Kaggle Dataset** so the download is not repeated.

**Session quality control (QC):** at least 300 valid trials, at least 80% accuracy at high contrast, and more
than 100 trials in biased blocks.

---

## Phase 2: behavioural modelling and reliability (Q1)
**Goal:** a valid estimate of "prior-updating speed" for each mouse, and evidence that it is a stable trait.

| Step | Task | Script (planned) |
|---|---|---|
| 2.1 | Fit delta-rule models (stimulus and action kernels) per session, per mouse and per half of the sessions | `02_fit_behavior.py` |
| 2.2 | Split-half reliability, ICC, control for laboratory and accuracy | `03_summarize.py` |
| 2.3 | **Parameter recovery:** simulate data with known α and w and refit; check α–w trade-offs (pilot: ρ = −0.54 for the stimulus kernel) | `04_fit_models.py` (+ `05_summarize_models.py`) |
| 2.4 | **Cross-validated model comparison:** stimulus, action, hybrid (both kernels), Bayes-optimal (hazard-rate model), and a lapse model | `04_fit_models.py`, notebook `02_behavior_models` |
| 2.5 | **Engagement control:** separate disengaged trials (GLM-HMM) and re-estimate α | planned `06_engagement.py`; done instead as a disengagement covariate in step 09 |
| 2.6 | **Hierarchical estimation:** shrinkage estimates of α so that mice with few sessions can be used | planned `07_hierarchical_alpha.py`; not needed after step 03 |

**Pilot result (80% of the data, preliminary):** the action kernel wins in 99% of mice. The reliability of α in
the action kernel is r = 0.52 (Spearman–Brown 0.69), unchanged by controlling for laboratory and accuracy.

> **Gate 1 (Go/No-Go):** Spearman–Brown reliability ≥ 0.5 and parameter recovery r ≥ 0.8.
> If it fails, the project turns to "why updating speed is not stable", which is also publishable.

---

## Phase 3: typology of mice (Q2): continuous or discrete?
| Step | Task |
|---|---|
| 3.1 | Feature space per mouse: log α, w_prior, action vs stimulus share (hybrid model), lapse |
| 3.2 | GMM with BIC for k = 1 to 6; dip test on log α; gap statistic |
| 3.3 | **Cluster stability:** cluster halves 1 and 2 separately and compare with the Adjusted Rand Index |
| 3.4 | Relate clusters to laboratory, sex, age and training duration (clusters should not reflect laboratories) |

- **Note:** in the pilot, BIC strongly preferred k = 2 over k = 1, but this may come from outliers and had to be
  checked with 3.3.

---

## Phase 4: neural data and measures
**Input:** Brain-Wide Map (about 450 sessions, 700 probes, 140 mice). Good units (QC label = 1) only; regions
named with the Beryl atlas.

| Step | Task | Script (planned) |
|---|---|---|
| 4.1 | Download spike times, clusters and channels per probe; store spike counts in the **pre-stimulus** window (−600 to −100 ms) per trial and neuron | `08_neural_extract.py` |
| 4.2 | **Prior decoding:** linear decoder (cross-validated ridge or logistic regression) per region and session, predicting the block from pre-stimulus activity | `09_neural_prior.py` |
| 4.3 | **Control for slow drift:** significance against **pseudo-sessions** (synthetic blocks with the task's structure), as in Findling 2025 | `09_neural_prior.py` |
| 4.4 | **Neural updating speed:** decoder output around block switches; fit a time constant (τ_neural) or α_neural. Measured against the true block to avoid circularity | `09_neural_prior.py` |
| 4.5 | **Secondary measures:** baseline firing rate and its change between blocks | — |

**Kaggle parallelisation:** probes are split across notebooks with `--shard`. At most 4–5 concurrent notebooks
for downloading (IBL server rate limits); up to 20 for processing.

---

## Phase 5: brain–behaviour link (Q3)
**Key risk shown by the pilot:** α from a single session is very noisy (single-session ICC about 0.09), and
Brain-Wide Map mice usually have only a few behavioural sessions. Hence two levels of analysis:

| Level | Question | Statistics |
|---|---|---|
| **A. Between mice (trait)** | Do mice that are faster behaviourally (hierarchical α from all their sessions) have a shorter τ_neural in region X? | Mixed model `τ_neural ~ α_behav + (1 + α_behav \| region) + (1 \| lab)`, per-region correlations with FDR correction, and disattenuation by reliability |
| **B. Within session (state)** | In the recorded session, does behavioural speed match neural speed? | Session-level mixed model and permutation test across sessions |

**Controls:** number of neurons, total firing rate, probe depth and location, session accuracy and laboratory.

> **Gate 2:** power analysis before the final test. With the available n mice per region, what is the smallest
> detectable effect? Regions with fewer than 10 mice enter only the pooled analysis.

---

## Phase 6: robustness and reproducibility
- **Leave-one-lab-out:** results must not depend on one laboratory.
- **Alternative analysis choices:** time window, QC threshold and decoder type.
- **Alternative models:** e.g. Bayes-optimal with an individual hazard rate.
- **Independent data (optional):** IBL wide-field imaging, or behaviour-only mice (for Q1 and Q2).

## Phase 7: theoretical model (optional)
- **Bayesian observer** with an individual belief about the block-switch hazard rate. Is a high α equivalent to
  believing the environment is volatile?
- **Small RNN** trained on the same task, varying one parameter (e.g. a time constant) to reproduce the range of
  α across mice.

## Phase 8: figures, writing and dissemination
**Planned main figures:**
1. Task, model and example fit
2. Distribution of α, reliability and model comparison (Q1)
3. Typology: continuous or discrete (Q2)
4. Brain-wide prior decoding and τ_neural
5. Brain–behaviour link (Q3)
6. Robustness and theoretical model

**Paper structure:** Introduction, Results (Q1 to Q3), Discussion, Methods, and Code/Data availability (this
GitHub repository + Kaggle notebooks).

**Dissemination:** preprint first; a journal is chosen later.

---

## Approximate timeline (part-time work)
| Phase | Time |
|---|---|
| 1–2 | 2–3 weeks |
| 3 | 1 week |
| 4 | 3–4 weeks |
| 5 | 2 weeks |
| 6–7 | 2–4 weeks |
| 8 | 3–4 weeks |
| **Total** | **about 3–4 months** |

## Working protocol for each step
1. Scripts and notebooks are written and pushed.
2. The notebook is run on Kaggle.
3. `summary.txt` (and optionally the results) are pushed back to the repository.
4. The results are analysed and the next step is decided.
5. Every important finding is recorded in `docs/results_log.md`.
