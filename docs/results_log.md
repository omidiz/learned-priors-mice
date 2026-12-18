# Results log

Chronological record of every analysis step and its outcome. "Review" refers to the internal review rounds of
the analyses and the manuscript draft.

## 2026-11-30: behavioural pilot (trial run, ~80% of the data, outside Kaggle)
- **Size:** 4,701 sessions, 217 mice (172 mice with 4 or more sessions for split-half analysis)
- **Model comparison:** the action kernel beats the stimulus kernel in 99% of mice (median ΔNLL ≈ 274)
- **Updating speed:** α (action) median 0.26 (IQR 0.21–0.29), i.e. a memory of about 3–4 trials
- **Split-half reliability:** log α (action) r = 0.52 [0.39, 0.64], Spearman–Brown = 0.69; after controlling for
  laboratory and accuracy r = 0.51
- **Single-session ICC:** about 0.09, so many sessions are needed for a good estimate
- **Model-free measure (τ_mf):** not reliable (r = 0.05)
- **α–w trade-off:** ρ = −0.19 (action) and −0.54 (stimulus) → parameter recovery needed
- **To repeat:** with the full data on Kaggle

## 2026-11-30: behavioural pilot on Kaggle (first run) → `results/pilot01/`
- **Download:** 4,855 of 5,756 sessions. 898 sessions failed because:
  - about 855 sessions have a data revision whose folder name contains `#`, which was not URL-encoded →
    **fixed**;
  - about 43 sessions have no trials file at all.
- **To rerun:** the missing sessions come mostly from a few laboratories and could bias the sample.
- **Size:** 222 mice after QC; 175 mice for split-half analysis; 61 Brain-Wide Map mice.
- **Model comparison:** the action kernel wins in 99% of mice (replicates Findling 2025).
- **Speed:** α (action) median 0.256 [0.21, 0.29], τ ≈ 3.4 trials.
- **Reliability:**
  - log α (action): r = 0.52 [0.39, 0.64], Spearman–Brown = 0.68; after controlling for laboratory, accuracy and
    trial count r = 0.515
  - w_prior: r = 0.63
  - bias_shift: r = 0.79
- **Single-session ICC:** 0.086
- **Key observations:**
  1. About 10 mice with very small α (log10 α < −1.5) are outliers. They probably use the prior little (w ≈ 0),
     so α is not identifiable for them. The better GMM BIC for k = 2 probably comes from these outliers.
  2. In block-switch curves, slow and fast groups differ mostly in the **final level** (0.69 vs 0.74), not in the
     **speed** of reaching it.
  3. α of the action kernel is nearly unrelated to τ_mf (ρ = −0.13), whereas α of the stimulus kernel is related
     (ρ = −0.52). The action kernel may therefore reflect the **timescale of choice history (perseveration)**
     more than block inference.
- **Conclusion:** Gate 1 (Spearman–Brown ≥ 0.5) provisionally passed, but interpreting α requires a hybrid
  (stimulus + action) model and parameter recovery.

## 2026-11-30: step 02, model family (Kaggle) → `results/step02/`
**Data**
- 5,314 of 5,756 sessions; 316 mice; 220 mice for split-half analysis; 155 Brain-Wide Map mice.
- **Not downloaded:** 396 sessions that are not on the public S3 bucket (404; mostly hoferlab and
  mrsicflogellab, project `practice`) and 43 sessions without trial data. This is a data-availability limit,
  not a code bug.

**Model comparison (CV)**
- Best model: stim+action in 61% of mice, action in 22%, bayes+action in 17%.
- Hybrid models beat action in about 73% of mice (total Δ = −12,791 nats).

**Prior use:** 313 of 316 mice.

**Recovery**
- Models recovered with 63–85% accuracy.
- Parameters with all sessions ρ = 0.73–0.98. With 4 sessions: α_a 0.78–0.95; α_s 0.47–0.66; h 0.65–0.72.

**Reliability (Spearman–Brown)**
- Weights: w_b = 0.88, w_a = 0.77, w_s = 0.71
- Speeds: α_a = 0.65, h = 0.49–0.58, α_s = 0.45

**Unexpected finding**
- In the stim+action model, about 60% of mice (group A) have a **slow** component (α_s ≈ 0.03–0.1) with a
  **negative weight** on stimulus history. About 30% (group B) have a **fast** component with a **positive**
  weight.
- Group agreement between session halves: 80% (chance: 60%).
- **Confounds:** group A is mostly mice of the `angelaki_mouseASD` project (91 of 98 angelakilab mice), which
  have more sessions (median 15 vs 3).
- **Literature:** Noel et al. (Nature Neuroscience 2025) showed with the same data that autism-model mice (Fmr1,
  Cntnap2, Shank3B) update the prior more slowly and rely more on the long-run average prior. Group A is
  probably that computational signature.

**Implications**
- Mutant mice must be separated (genotype information needed).
- The research gap became sharper: does the same axis (updating from recent events vs long-run average) exist as
  a continuum among **wild-type** mice, and is it accompanied by the same neural shift (from sensory to frontal
  cortex) in the Brain-Wide Map?

## 2026-12-01: step 03, genotype, win+lose model, data-volume control → `results/step03/`
**Groups (from the `line` field):** 296 wt, 56 autism models (Cntnap2 22, Shank3 18, Fmr1 16), 15 C57 controls
from the same laboratory. After QC: 245 wt.

**Model comparison (wt only, CV)**
- Best model: win+lose in 36% of mice, stim+action in 30%, action in 19%, bayes+action in 15%. No single
  winner; heterogeneity across mice.
- **win+lose:**
  - the history of rewarded choices is fast (α_r = 0.34, about 2–3 trials; w_r = 1.3);
  - the history of error choices is slow and positive (α_e = 0.08, about 12 trials; w_e = 1.2);
  - the error component is poorly recovered (ρ = 0.46) and has low reliability (0.39–0.43). *(Later traced to a
    simulation bug; see step 13F.)*

**Reliability in wt (Spearman–Brown)**
| | All sessions | Last 4 sessions only (2 vs 2) |
|---|---|---|
| w_b (bayes) | 0.87 | 0.73 |
| w_r (win+lose) | 0.83 | 0.75 |
| w_a (action) | 0.78 | 0.66 |
| w_s (stim) | 0.76 | 0.63 |
| α_a (action) | 0.66 | 0.45 |
| α_a (in hybrid models) | 0.64–0.66 | 0.51–0.55 |
| weight parameters of hybrid models | 0.60–0.79 | 0.24–0.48 |

→ **Prior weight ("how much")** is the most stable individual trait, even with 4 sessions. **Choice-history
speed (α_a)** is moderate. Hybrid models are over-parameterised with little data.

**Genotype: main result**
- **With all sessions:** mutants vs same-lab controls show small differences: α_a p = 0.024, w_b p = 0.02,
  w_r p = 0.037, AUC = 0.74.
- **With equal session numbers (last 4 sessions):** all mutant–control differences disappeared (p 0.16–1.0;
  AUC = 0.41, chance level).
- The "negative stimulus weight signature" also largely disappeared with equal data: wt 53%, controls 67%,
  mutants 69–86%.
- **Remaining differences from wt of other laboratories:** same-lab controls partly show the same difference
  (w_r: p = 0.04), so this is a laboratory or cohort effect.
- **Conclusion:** in these models and with data volume controlled, **the genotype effect is not robust**. The
  "autism-like" index also has low reliability in wt (0.31). An "autism spectrum" framing is **not** supported.
- **Caution:** Noel et al. used different analyses and measures. This is not a direct contradiction; the
  genotype effect was simply not reproduced in our models with data volume controlled.

**Continuous or discrete (Q2)**
- α_a in wt is **unimodal** (dip p = 0.99). The autism-index score is also unimodal.
- Bimodality of h (bayes+action) and α_s is probably artefactual: values piling up at the grid boundary
  (h = 0.002) and two local optima in weakly identifiable models.
- **Provisional answer:** a continuum. Stricter test with a parametric bootstrap in phase 6.

**Implications for the neural phase**
- **Population:** wt only, especially the 155 Brain-Wide Map mice.
- **Target parameters:** prior weight (w_b, w_a or w_r) and choice-history speed (α_a); both estimable with
  4 sessions.
- **Required covariates:** laboratory, training volume and stage.

## 2026-12-01: step 04, neural extraction → `results/neural/`
- 722 of 723 probes (one failed because of mismatched file lengths; a guard was added to the code).
- 78,193 good units (label = 1) in 269 Beryl regions, 483 sessions, 148 mice. Output about 65 MB (from about
  257 GB of raw data).
- **Initial decoding test (60 sessions):**
  - decoding of the true block is weak: with all units only 15% of sessions have p < 0.05;
  - decoding of the mouse's **subjective prior** (action kernel with α fitted on the same session; pseudo-sessions
    simulated from the model) is stronger: 29% with all units, 23% in Cosmos, 15% in Beryl (chance 5%);
  - **problem:** neural speed based on the "best decoded α" is biased toward slow α by drift. A switch-aligned
    curve (early_frac) was used instead. τ fitted for one region in one session often hits the bound.

## 2026-12-01: step 05, prior decoding and brain–behaviour link → `results/step05/`
**Size:** 473 sessions, 145 mice, 4,351 rows (session × region).

**Replication of Findling 2025: successful ✅**
- The subjective prior is significant in all 10 Cosmos divisions (Fisher + FDR).
- Significant in 31 of 186 Beryl regions (q < 0.05). Top regions: CP, MRN, MOs, SCm, VISa, APN, SNr, CA1, RT, MOp.
- With all units: 27% of sessions p < 0.05.

**Between-mouse link (wt, n = 144): null**
- w_b vs z_prior: ρ = 0.09 (p = 0.27)
- w_a vs z_prior: ρ = 0.01
- α_a vs early_frac: ρ = −0.07
- At the Cosmos level nothing passed FDR (minimum q = 0.81). Exploratory: TH firing rate with w_a, ρ = 0.29,
  p = 0.003, but q = 0.81.
- Within session (n = 473) also null: ρ = 0.02.

**Diagnosis: reliability of the neural measures**
- Test–retest between two recording sessions of the same mouse (109 mice):
  - z_prior: ρ = −0.03
  - z_block: ρ = 0.06
  - switch_amp: ρ = −0.01
  - firing rate: ρ = 0.15
  - Cosmos divisions: all between −0.11 and 0.31
- Behaviour, by contrast, is stable: w_b in BWM mice r = 0.71; session-wise w_a between two sessions ρ = 0.35.
- **Interpretation:** each recording samples different neurons or regions and the prior signal in one session is
  weak, so the neural measure is **not a stable trait of the mouse**. The ceiling on the observable correlation is
  ≈ √(rel_b × rel_n) ≈ 0.
- **Conclusion:** the null between-mouse result is **not evidence of no relation**. It is a measurement limit of
  the Brain-Wide Map design for individual differences.

## 2026-12-01: step 06 (code), trial-level coupling
- **Test:** does the prior decoded from pre-stimulus activity predict the mouse's choice beyond its own
  behavioural model? Coefficient in a choice model, Wald z.
- **Two artefacts found and fixed during testing:**
  1. **Previous trial:** pre-stimulus activity encodes the previous choice and outcome → previous choice, reward
     and their interaction were controlled.
  2. **Contiguous-fold CV:** each fold's prediction is pulled toward the mean of the other folds, producing a
     spurious **negative** coupling (Stouffer z ≈ −6) → fold indicators were added and z returned to about zero.
     An important methodological point for decoding studies.

## 2026-12-01: step 06, trial-level coupling (Kaggle) → `results/step06/`
**Data:** wt, 473 sessions, 145 mice. Wald z of the neural prior (all units) in a choice model containing the
psychometric terms, behavioural prior, drift, previous trial and CV-fold effects.

**All sessions**
- Low contrast: mean z 0.215 (t: p = 3e−5)
- High contrast: 0.171 (p = 2e−4)
- Mouse level (145 mice): low p = 0.029, high p = 0.002

**Sessions with a decodable prior (p_prior < 0.05; 128 sessions, 77 mice)**
- Low contrast: z = 0.68 (p = 6e−9)
- High contrast: 0.33 (p = 9e−4)
- **Low > high:** Δz = 0.34, Wilcoxon p = 0.003
- Mouse level: low 0.66 (p = 6e−6)

**Dose–response:** stronger prior decoding, stronger coupling. ρ(z_prior, wald_low) = 0.37 and
ρ(z_prior, wald_high) = 0.22. Partly a matter of statistical power.

**Regions (Stouffer + FDR)**
- Cosmos: MB positive (q = 0.04). HPF negative (q = 0.004) and OLF negative (q = 0.04) need caution.
- Beryl: no region passed FDR (exploratory: CA1 negative, GPe and PL positive).

**Interpretation:** the prior encoded in the brain predicts choices **beyond** the behavioural model, more strongly
at low contrast (where the prior should matter), so trial-to-trial fluctuations of the neural prior are
behaviourally meaningful.

**Caveat:** part of the coupling is also seen at high contrast, so part may be motor preparation or signals other
than the prior.

## 2026-12-01: step 07 (phase 6), robustness → `results/step07/`
**A. Leave-one-lab-out (wt, n = 150): stable ✅**

| Parameter | Spearman–Brown range |
|---|---|
| w_b | 0.85–0.88 |
| w_r | 0.80–0.85 |
| w_a | 0.76–0.80 |
| w_s | 0.72–0.78 |
| α_a | 0.61–0.71 |
| α_r | 0.59–0.69 |
| h | 0.45–0.58 |

No single laboratory drives the reliability.

**B. Continuum (wt, n = 245; bootstrap from a normal distribution)**
- The dip test is not significant for any continuous parameter (p 0.24–0.89) → **unimodal** ✅
- Exception: h (p = 0.001), because h is fitted on a discrete 20-value grid and 4.5% sit on the bound →
  artefactual.
- GMM prefers two components for α_a, α_r, w_a and w_s (p = 0.003) but not for w_b and w_r. Against a normal null,
  GMM rejects **normality** (skew or heavy tails), not unimodality.
- **Conclusion:** distributions are unimodal but non-Gaussian. No evidence for discrete types.

**C. Power and reliability ceiling (145 BWM mice)**
- Smallest ρ detectable with 80% power: 0.23
- Neural reliability (test–retest, 109 mice): z_prior = −0.03 [−0.20, 0.15]; firing rate = 0.15 [−0.07, 0.36]
- Behavioural reliability in BWM mice: w_b = 0.83, w_a = 0.79, α_a = 0.53
- Even if the true ρ = 1, the maximum observable ρ ≈ 0.35 (using the upper CI bound). 80% power requires a true
  ρ ≥ 0.65.
- Neural reliability of 0.5 would require at least about 6 recordings per mouse from the **same circuits** (upper
  bound); with the point estimate, practically impossible. *(This claim was withdrawn in step 11.)*
- **Conclusion:** the between-mouse test could only have ruled out very strong relations.

**D. Trial-level coupling (controlling for the previous stimulus side)**
- Main result unchanged: all sessions z = 0.215 (p = 3e−5); decoded sessions 0.68 (p = 6e−9).
- **Decoded sessions (128 sessions, 77 mice):**
  - zero contrast: z = 0.50 (p = 1e−6)
  - 6.25% contrast: 0.49 (p = 6e−7)
  - higher contrasts: 0.32 (p = 0.001)
- **Without early-movement trials** (about 20% of trials, RT < 80 ms):
  - zero: 0.44 (p = 4e−6; mouse level p = 5e−5)
  - 6.25%: 0.35
  - higher: 0.26
  - → **not explained by early motor preparation** ✅
- **Zero vs high:** difference not significant (p = 0.10–0.16).
- **Interpretation:** the prior is additive in logit space, so an equal coefficient at all contrasts is what the
  model predicts; its effect in probability space is larger at low contrast. Wald z is lower at high contrast
  because choices are nearly deterministic and carry less information. **The earlier claim "low > high contrast"
  (p = 0.003 in step 06) was not confirmed with three contrast bins and is dropped.**
- **Regions:** MB positive (q = 0.04); HPF and OLF negative (q < 0.05). No Beryl region passed FDR.

## 2026-12-01: step 09 (behavioural revision after review) → `results/step09/`
**Bug fix:** in win+lose simulations, rewards and errors were read from the real trials, so win+lose recovery in
step 03 was underestimated. Fixed.

**A. Noise ceiling (wt, n = 150; all sessions)**
- Ceiling (expected reliability if the parameter were perfectly constant): weights 0.93–0.95; speeds 0.82–0.91.
  **Speed is therefore intrinsically harder to measure (the review was right).**
- Observed / ceiling (corrected reliability):
  - w_b (bayes) = 0.93, w_r = 0.88, w_a = 0.82
  - α_r = 0.73, α_a = 0.73, h = 0.63
- **Bootstrap of the weight–speed difference (500 resamples):**
  - action: 0.09 [−0.04, 0.24] (not significant)
  - win+lose: 0.15 [−0.00, 0.32] (p = 0.03, borderline)
  - bayes: 0.30 [0.14, 0.53] (significant)
- **Last 4 sessions:** speeds fall further behind (α_r = 0.37, α_a = 0.55 vs w = 0.75–0.83).
- **Conclusion:** the claim "how much, not how fast" **was too strong**. Much of the difference comes from
  measurement. After correction, the difference is small or borderline for choice-history models and clear only
  for the block hazard rate (h).

**B. Unbiased trials (choice repetition without blocks)**
- Choice repetition is itself a stable trait (Spearman–Brown = 0.68).
- Its correlation with block-prior weights: w_a = 0.34, w_r = 0.21, w_b (bayes) = 0.06 (n.s.),
  w_b (bayes+action) = −0.07 (n.s.).
- Reliability after controlling for choice repetition: w_b (bayes) = 0.865 (unchanged), w_r = 0.81,
  w_b (bayes+action) = 0.77, w_a = 0.67.
- → **Block-prior weight is a trait distinct from choice repetition** ✅

**C. Covariates**
- Prior weight correlates **negatively** with **visual sensitivity**: w_b (bayes+action) = −0.42, w_a = −0.35,
  w_r = −0.26. Also negative with RT (−0.31 to −0.37). Sex and age have no effect.
- → Mice with lower sensory sensitivity rely more on the prior; **consistent with the Bayesian prediction** ✅
- Reliability after controlling for all covariates: w_b (bayes) = 0.82, w_r = 0.80, w_b (bayes+action) = 0.66,
  w_a = 0.62.

**D. Temporal stability (early vs late sessions)**
- Weights: 0.58–0.70 (vs 0.78–0.87 for odd/even)
- α_a: 0.61; α_r: 0.41; h: 0.20–0.34
- → Part of the differences changes with training (a state component). Weights have moderate-to-good temporal
  stability.

**E. Continuous h:** unimodal (dip bootstrap p = 0.14); reliability 0.52. The earlier bimodality was an artefact
of the discrete grid ✅

**F. Identity of the winning model across halves:** 49% agreement (chance 30%), κ = 0.27 → "model type" is not
stable; supports a continuum.

**G. Multivariate clustering**
- With 8 features: silhouette above the copula null (p ≈ 0.005). But cluster 0 has h = 0.002 (lower bound) in 76%
  of cases vs 5% in cluster 1 → **a weakly identifiable boundary region, not a behavioural type**.
- With the 4 win+lose features: only k = 2 borderline (p = 0.03).

## 2026-12-01: steps 10 and 11 (revision after review) → `results/step10/`, `results/step11/`
**Step 10: genotype with matched training history (15 controls; Cntnap2 = 20, Fmr1 = 16, Shank3 = 18)**
- Training history in the first4 window is nearly matched (median 24–28 prior sessions).
- AUC: first4 = 0.61 [0.46, 0.76], mid4 = 0.49, last4 = 0.46, rand4 = 0.54; all permutation p > 0.1.
- 128 tests; **no effect passed FDR** (minimum q = 0.44).
- **Nominal effects (p < 0.05) are in the direction reported by Noel et al.:** reduced zero-contrast bias shift in
  mutants in first4 (g = −0.77 [−1.55, −0.11], p = 0.011); Shank3 with slower α_a (g = −1.04, p = 0.003).
- **Power:** smallest effect detectable with 80% power d ≈ 1.0 per line and d ≈ 0.8 for all mutants pooled.
- **Conclusion:** the public data are insufficient to confirm or reject a genotype effect. Directions agree with
  Noel et al. The genotype section is only a methodological caution.

**Step 11: neural (200 pseudo-sessions, permutation null, fold-wise α, base model with 3 previous trials and
win+lose)**
- **Decomposition of z_prior reliability:**

| Reliability level | r [95% CI] |
|---|---|
| Within session (same units, first vs second half), all units | 0.17 [0.07, 0.26] (Spearman–Brown 0.28) |
| Within session, Cosmos | 0.08 |
| Between sessions, same Cosmos division (residual) | 0.006 [−0.11, 0.11] (n = 338) |
| Between sessions, same Beryl region (residual) | 0.075 [−0.02, 0.19] (n = 355) |
| Between sessions, all units | −0.02 |

  → **The neural measure itself is noisy even within a session.** The zero between-session reliability is not only
  due to anatomical differences. The "6 sessions" claim was withdrawn.
- **Regions at the mouse level (one-sided test + FDR):**
  - All units: model null z = 0.82 (p = 1e−11); permutation null z = 0.39 (p = 2e−8) → brain-wide prior encoding
    is robust under both nulls ✅
  - Cosmos: model null 10/10; permutation null 4/10 (Isocortex, TH, MB, CB).
  - Beryl: model null 23/140; permutation null 1/140 (DG).
  - → **The regional map is sensitive to the choice of null.** The model-based null (Findling's method) is more
    liberal. Both are reported in the paper.
- **Coupling with a strong base model (fold-wise α, 3 previous trials, win+lose):**
  - All sessions: wald_low = 0.20 (session level p = 1e−4; **mouse level p = 0.045**); high: mouse level
    p = 0.002; zero contrast n.s.
  - Decoded sessions (77 mice, mouse level):
    - wald_low = 0.61 (p = 1e−5)
    - zero = 0.44 (p = 2e−4); zero without early movements = 0.38 (p = 4e−4)
    - high = 0.38 (p = 0.002)
  - **Effect size:** one SD of the neural prior changes the choice probability by 4.2 percentage points at zero
    contrast, 3.2 at 6.25% and 2.3 at high contrast.
  - **By region group (Beryl, mouse level):** motor/striatal = 0.01 (n.s.); sensory = −0.05 (n.s.);
    **associative/hippocampal = −0.22 (p = 6e−4)**; motor vs associative p = 0.004.
  - → Positive coupling **does not come from motor regions** (answer to the review). It is seen at the brain-wide
    population level. Negative coupling in associative regions is exploratory and needs cautious interpretation.

## 2026-12-01: step 12, control for uninstructed movements → `results/step12/`
**Features:** whisker motion energy (left and right), pupil, wheel displacement and speed, and licks, in the
−600 to −100 ms window. 473 sessions, 145 mice.
- Movements explain about **10.5%** of the variance of neural activity (median).

**Prior decoding (all units, mouse level)**
- All sessions: z from 0.82 (p = 2e−11) to **0.32 after removing movements** (p = 0.002).
- Decoded sessions: z from 2.63 to 1.45 (p = 1e−7).
- Cosmos after movement removal (p < 0.05 uncorrected): MB, TH, Isocortex, HB, HY, CB remain significant; CNU,
  HPF, CTXsp and OLF no longer are.
- → **About half of the prior signal covaries with movements, but a significant movement-independent part
  remains.**

**Choice coupling (mouse level)**

| Condition | All sessions (145 mice) | Decoded sessions (77 mice) |
|---|---|---|
| Base model | zero: n.s.; 6.25%: p = 0.008; high: p = 0.0008 | zero: z = 0.44 (p = 2e−4); ΔP = 4.2% |
| + movements in the choice model | nearly unchanged | zero: z = 0.45 (p = 6e−5); ΔP = 4.2% |
| + movements removed from neurons | 6.25%: p = 0.046; high: p = 0.011; zero: n.s. | zero: z = 0.21 (p = 0.023); 6.25%: 0.28 (p = 0.011); wald_low: 0.35 (p = 0.002); ΔP zero = 2.0% (p = 0.016) |

**Interpretation**
- Movements themselves do not explain the coupling: adding them to the choice model has no effect.
- Removing movement-related variance from neurons **roughly halves** the coupling, but it **remains significant**
  in decoded sessions.
- Linear removal is conservative: any prior signal correlated with movement is removed too, so this is a lower
  bound.
- (An initial test on 30 sessions had shown an increase; the full data showed a decrease of about 50%.)

## 2026-12-01: step 13, response to the second review round → `results/step13/`
**A. Is the coupling caused by misspecification of the behavioural model? No ✅**
- A **synthetic null** (a fake decoder with the same correlation with the prior and the same residual
  autocorrelation) is ≈ 0 in **all quintiles** of decoding quality (−0.02 to +0.01).
- Real coupling by quintile: −0.34, 0.09, 0.07, 0.41, 0.72.
- **Excess over the synthetic null:** all sessions 0.17 (mouse level p = 0.007); decoded sessions 0.70
  (p = 6e−6).
- **Saturated base model** (true block, 4 Bayesian traces, 6 stimulus and choice traces, movements):
  - decoded: 0.52 (p = 7e−5); zero contrast 0.29 (p = 0.008)
  - all sessions: 0.16 (p = 0.007)
- **Cross-validated selection** (decodable in the first half; 53 sessions, 41 mice): coupling in the second half
  0.43 (p = 0.009); with the saturated base 0.37 (p = 0.02).
- **Cosmos** (decoded, against the synthetic null): CB 1.12 (p = 0.0009), MB 0.55 (p = 0.025), TH 0.47
  (p = 0.02), CNU 0.47 (p = 0.03), Isocortex 0.34 (p = 0.05). HPF ≈ 0.
- **Unresolved at this stage:** in the worst-decoding quintile coupling is negative (−0.34) and the synthetic null
  does not explain it. Resolved in step 14C.

**B. Why do the two nulls differ? ✅**
- Model-simulated priors have **less slow structure** than real priors (low-frequency power 0.385 vs 0.413,
  p = 4e−15; lag-50 autocorrelation also differs).
- Priors from other sessions match the real ones (0.428 vs 0.413, p = 0.33).
- R² under the model null is lower and less dispersed (mean −0.086 vs −0.071; SD 0.074 vs 0.091).
- → **The model-based null (Findling's method) is poorly calibrated and makes the test more liberal.** The
  permutation null is better calibrated. An important methodological finding.

**C. Strictest encoding test (permutation null + movement removal)**
- All units: z = 0.09 (p = 0.29) → **not significant** ⚠️
- Cosmos: only **MB** is significant (0.40, p = 0.004). TH trends (0.22, p = 0.08).
- → Much of the prior signal covaries with uninstructed movements. Movement-independent encoding under a calibrated
  null is robust only in the **midbrain**. The "brain-wide encoding" claim must be tempered.

**D. Within-session reliability of raw R²:** r = 0.26 (Spearman–Brown 0.41) → measurement noise is intrinsic, not
a Monte Carlo effect of z.

**E. Sensory sensitivity (207 mice, full data): strengthened ✅**

| Sensitivity measure | Raw | Control lapse | Control lapse + choice repetition | + data volume |
|---|---|---|---|---|
| Accuracy at 6.25–12.5% | −0.21 | −0.21 | −0.30 | −0.37 |
| **Balanced accuracy** | **−0.40** (p = 3e−9) | −0.41 | **−0.49** (p = 3e−10) | −0.55 |
| Psychometric slope | −0.28 | −0.31 | −0.42 | −0.46 |
| Slope on unbiased trials | −0.19 | −0.19 | −0.23 | −0.28 |

**F. win+lose recovery (corrected code)**
- All sessions: α_r = 0.93, w_r = 0.98, α_e = 0.94, w_e = 0.93
- 4 sessions: 0.82, 0.94, 0.82, 0.75
- (The earlier α_e = 0.46 was due to the bug.)

**G. Missing data:** hoferlab (54% of sessions) and mrsicflogellab (52%) are systematically incomplete (38 mice).
Other laboratories miss less than 4%. Leave-one-lab-out analysis showed the results do not depend on laboratory.

---

## Step 14: third review round (neural run locally, 3 minutes; behavioural run on Kaggle)

**A. Coupling with the saturated base + movements removed from neurons + synthetic null (all units)**

| Subset | Without movement removal | With movement removal |
|---|---|---|
| Decoded (77 mice) | 0.61 (p = 8e−6) | **0.53 (p = 8e−5)** |
| Decoded, zero contrast | 0.30 (p = 0.006) | **0.21 (p = 0.044)** |
| CV selection, second half (53 sessions, 41 mice) | 0.44 (p = 0.002) | **0.39 (p = 0.006)** |
| All sessions (145 mice) | 0.16 (p = 0.013) | 0.11 (p = 0.077, n.s.) |

ΔP about 2.2% per SD (p = 2e−5).

**B. Brain divisions (decoded, saturated base minus synthetic null, FDR over 10 divisions)**
- Without movement removal: only **MB** (0.84, q = 0.006). CB 0.64 (q = 0.06).
- With movement removal: only **MB** (0.61, p = 0.004, q = 0.043). CB 0.46 (p = 0.09, n.s.).
- → **The review was right: the cerebellum does not survive movement removal.** The midbrain is the only division
  that survives both the strictest encoding test and the strictest coupling test. This resolves the MB/CB
  inconsistency.
- The division map is sensitive to the base model (CB in step 13 with the ordinary base), so it is reported as
  exploratory.

**C. Negative coupling in the worst decoding quintile**

| Quintile | ρ total | ρ within fold | ρ between folds | Wald |
|---|---|---|---|---|
| 1 (worst) | −0.29 | **+0.08** | **−0.88** | −0.27 |
| 3 | 0.02 | 0.16 | −0.66 | 0.17 |
| 5 (best) | 0.32 | 0.33 | 0.05 | 0.63 |

- The negative total correlation in weak sessions comes mainly from **anti-correlated means across contiguous
  folds**: a decoder without signal predicts the training mean, which is anti-correlated with the test-fold mean
  because the target changes slowly. This part is absorbed by fold indicators in the coupling model.
- At the fold level (2,345 folds): in the worst quintile 35% of folds have a negative test correlation (5% in the
  best quintile). The sign of each fold's coupling follows the sign of that fold's decoder: ρ = 0.28
  (p = 6e−10). Wald is −0.24 for negative folds and +0.18 for positive folds.
- Decoder weights are less consistent across folds in weak sessions (cosine 0.80 vs 0.89).
- Session-level regression: Wald depends on the within-fold ρ (z = 7.9) more than on the between-fold ρ (z = 3.3).
- → **The reviewer's hypothesis (sign inversion) is confirmed at the fold level.** A second mechanism
  (anti-correlated fold means) was also found. The negative-coupling puzzle is resolved: it is a methodological
  phenomenon arising from decoder sign instability in weak sessions.

**D. Sensory sensitivity in logit space (Kaggle, 207 mice; cross-split 150 mice)**

| Measure | Raw | Partial (lapse + repetition) | Cross-split (odd↔even) | Reliability-corrected |
|---|---|---|---|---|
| **logit (lapse-corrected)** | **−0.35 (p = 3e−7)** | −0.42 (p = 1e−7) | **−0.33** (−0.31, −0.36) | −0.42 |
| probit | −0.36 | −0.43 | −0.35 | −0.44 |
| contrast coefficients of win+lose | −0.28 | −0.38 | −0.27 | −0.33 |
| logit on unbiased trials only (no prior) | −0.27 (p = 9e−5) | −0.32 | −0.23 | −0.31 |
| unbiased slope | −0.19 | −0.23 | −0.17 | −0.22 |
| balanced accuracy (probability space) | −0.40 | −0.49 | −0.37 | −0.47 |

- The review was right: balanced accuracy still correlates with w_r after controlling for s_logit (−0.33,
  p = 1e−6). This is the mechanical effect; −0.40 and −0.49 were somewhat inflated.
- But the relation holds **fully** in logit space, cross-split, and even with sensitivity measured on trials
  without a prior. Reliabilities of the sensitivity measures are 0.90–0.96.
- **Headline number for the paper: ρ = −0.35 (logit), cross-split −0.33, corrected −0.42.**

**E. Bug in push_results:** a Kaggle run deleted newer files on the branch (`reset --soft` with a stale index).
The files were restored and the helper fixed (`reset --mixed`). Only this one commit was affected in the whole
history.

---

## Fourth review round: checks (`scripts/29_round4_checks.py`, no new data)

**A. Quantitative Bayesian-observer test.** Slope of log w_r on log sensitivity:
- Mice: **−0.11 [−0.16, −0.06]**. Cross-split −0.11; reliability-corrected −0.16.
- Ideal Bayesian observers on the IBL contrast set, with identical beliefs and differing only in sensory noise,
  measured the same way: **−0.03 to −0.24**, depending on decision noise (softmax β = 0.5 to ∞).
- Differing only in decision noise: **+0.91**.
- → The direction and size of the relation are consistent with Bayesian reweighting by sensory noise. The "general
  decision noise" hypothesis is rejected (it predicts a positive correlation).
- But ideal observers with identical beliefs produce a very small range of w, so most individual differences in w
  (about 88% of the variance) are independent of sensitivity and form a genuine trait.
- The simple prediction "w ∝ 1/s" (slope −1) does not hold with mixed contrasts and decision noise; this initial
  expectation was corrected by the simulation.
- The proposed "zero-contrast" test does not discriminate: in a Bayesian SDT observer, the criterion shift
  (σ_s·L/2μ) at zero contrast also grows with σ_s, so both cases predict a negative correlation.

**B. Fig 3D:** the sensitivity covariate in version 3 was raw accuracy (probability space). With logit
sensitivity, the reliability of w_r after controlling for all covariates is **0.76** (previously 0.80; without
controls 0.83).

**C. Midbrain nuclei (descriptive, permutation null without movement removal, uncorrected):** share of units:
MRN 30%, SCm 19%, APN 18%, PAG 8%. Encoding: **APN** 0.40 (p = 0.016, 39 mice) and **SNr** 1.40 (p = 0.02,
9 mice). SCm 0.29 (p = 0.14). MRN 0.09 (n.s.). The MB signal therefore comes mainly from APN and SNr, not from
MRN, which has the most units.

**D. Three-session discrepancy:** the download log lists 5,317 sessions as not failed, but the combined trial table
has 5,314. Probably 3 files are empty or duplicated; to be noted in the sample-flow table footnote.

**E. Fig 5B:** labels rewritten without "+" and with a separator line. The last column = all contrasts.

**F. Checks from the draft review (round 5):**
- All neural sessions are wild type: 483 sessions listed, 482 (148 mice) extracted, and 473 (145 mice) met the
  decoding criteria (at least 250 trials and 5 units). The "wild type" label for the 473 was inaccurate and was
  corrected.
- Wild-type behavioural sessions: 3,118 (all), 3,080 (CV), 2,938 (split-half).
- Bayes+choice is 14% (30 of 207 mice, i.e. 14.5%).
- Fig 3D with the logit covariate: win 0.76, choice 0.59, Bayes+choice 0.64, Bayes 0.79.
- Of 55 mutants, 54 had 4 or more sessions (genotype analysis).

---

## 2026-12-16: final writing, proofreading of Results against `results/`
Every number in `paper/sections/results.tex` was checked against the result files. Corrections:
- **Beryl regions under the model null:** the draft said 23 (step 11, one-sided tests). With the two-sided
  mouse-level tests used for Fig 4 and stated in Methods (step 13 metrics), 8 of 140 regions pass FDR (APN, CA1,
  DG, MG, MOs, MRN, TEa, VISa). Corrected to 8 of 140.
- **Update-rate reliability range:** 0.52–0.66 omitted the stimulus trace (α_s 0.43). Now "0.43–0.66 across the
  single-trace models".
- **Weight-vs-rate bootstrap:** the CIs logged in step 09 were not produced by any committed script. Added
  `scripts/30_ratio_bootstrap.py` (2,000 resamples of mice; output
  `results/step09/summary/weight_rate_ratio_bootstrap.json`): win+lose 0.15 [0.00, 0.33], choice 0.09
  [−0.04, 0.25], Bayes 0.30 [0.13, 0.53]. Point estimates unchanged; Methods now describe the procedure.
All other Results numbers matched.

## 2026-12-16: proofreading of Methods against the code
Every parameter and count in `paper/sections/methods.tex` was checked against `src/priorspeed/` and `scripts/`.
The sample-flow table, QC thresholds, grids, CV scheme, noise-ceiling repetitions (2), dip bootstrap (1,000),
decoding window, ridge penalties, pseudo-session count (200), synthetic-decoder null (50, shift 10–90%) and
coupling base model all matched. Corrections and additions:
- **2-D learning-rate grid:** 8 log-spaced values from 0.005 (not 0.002) to 0.9 (`hybrid.A_GRID2`).
- **Dip test:** stated that rates and hazard rates were tested in log space, excluding estimates at a grid bound
  (`scripts/12_robustness.py`, at most 4.5% of mice).
- **Model-identity κ:** the winner in each half is selected by BIC (`scripts/15_summarize_revision.py`).
- **Lapse correction:** γ = twice the error rate at 100% contrast, capped at 0.3; corrected proportions clipped
  to [0.02, 0.98] (`scripts/26_sensitivity_logit.py`).
- **Disengagement:** accuracy below 0.7 over the last ten high-contrast trials.
- **Movement features:** missing values set to the session mean; features with fewer than 50 valid trials omitted.
- **Pseudo-sessions:** stimulus sides are resampled with the blocks (contrast magnitudes kept).
- **Prior-decodable sessions:** now defined (all-units R² above the model-simulated null at empirical p < 0.05).
- **Cross-validated selection:** selection on the all-units decoding z of the first half.
- **Saturated base:** Bayesian priors at the grid hazard rates nearest to 0.005, 0.02, 0.05 and 0.2.
- **Neural reliability:** within session, z is not residualised (only raw R² is regressed on log units);
  between sessions uses the first two sessions of each mouse, with log units, trial count and region means
  regressed out (`scripts/17_neural_revision.py`).
- **Statistics:** regions and divisions tested only if recorded in at least 5 mice (decoding) or 10 mice
  (coupling).

## 2026-12-16: proofreading of Discussion
Every claim in `paper/sections/discussion.tex` was checked against Results and the result files. Corrections:
- **Weight vs rate after the noise ceiling** (also in Results): the gap narrows but does not disappear (win+lose
  0.19 → 0.15, CI [0.00, 0.33], p = 0.045; choice 0.12 → 0.09, CI includes 0; Bayes 0.35 → 0.30). "Largely
  disappeared / largely closed" replaced by "narrowed; small and marginal for the choice-based models".
- **Leave-one-laboratory-out:** only the split-half reliability of model parameters was tested this way
  (`scripts/12_robustness.py`). Methods ("No result depended on ...") and Limitations now say this.
- **Ideal-observer scaling:** the slope −1 is a naive expectation, not a single-contrast calculation; reworded.
- **Attenuation:** "well below what 145 mice can detect" overstated Results; now "near or below" at the
  within-session reliability and unobservable at the between-session reliability.
- **Negative coupling:** fold indicators absorb the fold-mean component; fold diagnostics expose sign flips
  (they do not correct them).
- **Midbrain nuclei:** order and wording aligned with Results (APN, SNr; descriptive, uncorrected).
- **Opening sentence:** exact sample (4,590 sessions, 316 mice) instead of "more than 4,500".

## 2026-12-16: leave-one-laboratory-out check of the sensitivity relation; proofreading of Introduction
**Leave-one-lab-out (`scripts/31_lolo_sensitivity.py`, output
`results/step14/sensitivity_logit/lolo_sensitivity.json`).** From committed results only. All labs reproduce the
paper (logit sensitivity vs w_r: raw −0.347, partial −0.415, cross-split −0.334; n = 207). With each of the 12
laboratories left out in turn: raw −0.28 to −0.38, partial −0.33 to −0.46, cross-split −0.25 to −0.38. For
sensitivity on unbiased trials: raw −0.22 to −0.31. The relation does not depend on any single laboratory.
Added to Results, Methods and Discussion (Limitations and the list of robustness checks).

**Introduction.** Corrections:
- Noel et al. (2025) report "a blunted update of priors" (PubMed abstract, PMID 40461847). The paper described
  this in three different ways ("make less use of the block prior", "altered prior updating", "reduced prior
  use"); all are now "blunted (prior) updating" in Introduction, Results, Discussion and Supplement.
- The novelty claim on individual brain-behaviour links is now qualified ("to our knowledge").
- The task description now states the wheel response.
All other statements and citations matched the Results.

## 2026-12-16: proofreading of the Abstract
- "matched ideal observers that differ in sensory noise" → "lay within the range predicted for ideal observers
  that differ only in sensory noise, whereas differences in decision noise predicted the opposite sign" (Results:
  −0.11 vs −0.03 to −0.24; decision noise +0.91).
- Coupling: the misspecification (synthetic-decoder) null is now named next to the saturated base.
- Midbrain: "Under a calibrated null with movements removed ..." mixed the decoding null with the coupling test;
  now "Under the strictest controls, the midbrain was the only division in which both prior decoding and choice
  coupling survived correction".
All numbers in the Abstract match Results. The Abstract is about 280 words.

## 2026-12-16: proofreading of figure captions and supplement
Each figure was checked visually against its caption and the result files (Figs 1–6, S1–S2), and every number in
the supplement against `results/step10/` and the download log. All numbers matched (Table S1 totals: 5,756
sessions, 439 missing, 368 mice, 56 affected; genotype g, CIs, p, AUCs, experience). Corrections:
- Captions now state what is plotted: z-scoring (Figs 1D, 2D); uncorrected Spearman ρ (Figs 2A–B, 6A); the
  synthetic decoders also preserve the residual temporal structure (Fig 5A); the behavioural reliability used in
  the attenuation curves (w_r in the neural mice, 0.78; Fig 6C); rows and columns of the recovery matrix (Fig S1).
- Results: the fold-level coupling numbers (ρ = 0.28, −0.24/+0.18) are from the worst-decoded quintile; stated.
- Supplement: leave-one-lab-out now also covers the sensitivity relation (script 31); the eight genotype measures
  are listed exactly (win+lose: win weight and rate only); the nominal effects are counted (10 of 128, about 6
  expected by chance), and the Shank3B choice weight (g = 0.92, p = 0.009) is reported next to its update rate.
- Not changed (figure labels): the figures say "stimulus" and "Shank3" where the text says "stim" and "Shank3B".

## 2026-12-16: figure labels harmonised with the text
Figures rebuilt with `python scripts/28_figures_v4.py --out figures` after label-only changes in
`scripts/13_figures.py`, `20_figures_v2.py`, `24_figures_v3.py` and `28_figures_v4.py`:
- model names as in the text: "stim", "stim+choice", "Bayes+choice", "win+lose" (Figs 1, S1);
- "Shank3B" instead of "Shank3" (Fig S2);
- parameter symbols typeset ($w_r$, $\alpha_r$, ...) in Figs 3, 6 and S1.
Figs 2, 4 and 5 are pixel-identical to the previous build; no data or statistics changed.
Fig S2A caption corrected: the bars show medians, not means.

## 2026-12-16: acknowledgement shortened
At the author's request, the Acknowledgements in `paper/main.tex` were shortened; they now thank the IBL for the
open data only.

## 2026-12-16: review round 5 (two rounds of reviewer comments)
Every comment was checked against the code and the result files; valid points were fixed. New numbers come from
`scripts/32_review_checks.py` (`results/review/summary_review.json`, Tables S2–S3 in `paper/tables/`) and
`scripts/33_synthetic_rho_check.py` (`results/review/synthetic_rho_check.json`; 130 sessions, runs in seconds).
- **Prior users:** the text said 242/245 by held-out prediction, but that number is an in-sample likelihood-ratio
  test (`scripts/05`, min p over six prior models < 0.001). By cross-validation the best prior model beats
  `none` in 207/207 mice (median gain 70 mnats/trial, minimum 6). Both are now reported with their definitions.
- **Decodable sessions:** 130 (77 mice), not 128; the old number came from the step-07 run. All coupling
  analyses already used 130.
- **Selection with the liberal model null:** with the permutation null (94 sessions, 62 mice) coupling is
  0.79 (base − synthetic, p = 1e-6) and 0.70 (saturated − synthetic, movements removed, p = 5e-6); with both
  nulls (78 sessions, 54 mice) 0.77 and 0.67.
- **Synthetic decoder:** the circular shift keeps the realised correlation with the target only on average
  (median |deviation| 0.06, mean ≈ 0). Null adjusted per session to zero deviation: 0.71 (p = 9e-7) and 0.55
  (p = 5e-5); the reproduced unadjusted values (0.70, 0.52) match the committed ones (0.69, 0.53).
- **win+lose error trace:** reliability w_e 0.39, α_e 0.43 (150 mice); recovery 0.93, 0.94 (all sessions;
  0.75, 0.82 with four sessions). Now reported.
- **Sensitivity vs every model's weight (Table S3):** choice −0.38, stim −0.35, Bayes −0.18 (partial −0.31),
  Bayes+choice w_b −0.49; w_e 0.06 (n.s.); hybrid choice weights positive (stim+choice +0.32, Bayes+choice +0.18).
- **Midbrain:** strict decoding q = 0.044 (86 mice; other divisions q ≥ 0.40); coupling q = 0.043; under
  cross-validated selection MB coupling 0.37, p = 0.059 (21 sessions, 18 mice); with permutation-null selection
  0.72, p = 0.005 (28 mice). Title and claims tempered ("an inverse association", "pre-stimulus signals",
  "candidate midbrain locus").
- **Methods:** coupling formula; decoding target (choice trace, no reward, not w_r); α fitted on the whole session
  and non-nested λ stated; permutation null has up to 200 samples (median 200; 12 long sessions excluded);
  FDR families; new Reproducibility subsection (download 30 Nov–1 Dec 2026, versions, seeds, resample counts).
- **Seeds:** the "random four sessions" genotype window used Python's salted string hash as seed, so its draw
  cannot be reproduced exactly; disclosed in Supplementary Note 1 and commented in `scripts/16`.
- **Sample flow:** 5,756 listed → 439 failed (396 absent, 43 without trials) → 5,317 logged as successful →
  5,314 in the trial table → 4,590 after QC.
- **Genotype:** experience values in the text are medians (24.5 vs 26.1–28.5); "mean" was wrong. The figure
  was right (medians). AUC permutation p for every window; bias-shift test marked post hoc; Table S2 lists all
  128 tests.
- **Other text:** rank-based wording instead of "80% of the variance"; Spearman ρ throughout for neural
  reliability; 0.78 explained as the Spearman–Brown correction of 0.64; "8 of the 140 Beryl regions recorded in
  ≥5 mice"; Fig 3C measures listed (probit not shown); "The author thanks"; duplicate Harris DOI removed.
- **Figures:** Fig 2D legend no longer overlaps the bars; Fig 2C legend moved clear of the data; p-values in
  Figs 4 and 5 formatted as in the text (0.29, 0.044, 0.006, 2×10⁻¹¹); Fig 5B margins; Fig 6A ylabel ρ.

## 2026-12-16: review round 6 (text and figures; computations prepared for Kaggle)
- LRT for prior users described as approximate (unpenalised likelihood at ridge estimates, learning rate not
  identified under the null, minimum of six p-values); it matters only near the threshold (statistic < 18.5 in 6
  mice, median 438). Cross-validation is the primary criterion.
- Cross-validation folds: five, or the number of sessions when fewer (78 mice; leave-one-session-out for 29).
- "Fully cross-fitted" was overstated for the coupling decoder: lambda was chosen on all folds, the training
  targets used learning rates fitted with the test fold, and units were scaled on the whole session. Methods now
  says so. A fully cross-fitted mode was added (`src/priorspeed/decode.py`, `PRIORSPEED_CROSSFIT=1`;
  `scripts/25_coupling_moveres.py --crossfit`), to be run on Kaggle (`notebooks/15_round6_review.ipynb`).
- Genotype random window: stable per-mouse seed (`zlib.crc32`) in `scripts/16`; rerun on Kaggle in the same
  notebook (windows 1–4, 5–8 and last 4 must reproduce step 10 exactly).
- Cerebellum wording (p = 0.022 before correction, q = 0.056); partial ρ −0.415 shown as −0.42 in text and
  Table S3 (half-up rounding); Table S3 gains the stimulus weight of stim+choice (ρ = −0.49, partial −0.48,
  cross-split −0.40); Table 1 row "In combined trial table"; Table S2 caption explains 51 mutants in window
  5–8; Results cite Table S2; Fig 1D caption (only w_r and α_r plotted).
- Abstract shortened to 249 words.
- Figures 4 and 5: larger text; Fig 5B marks the columns on the synthetic-null scale; Fig 4A labels wrapped.

## 2026-12-16: step 15 (Kaggle) — genotype with a stable seed; fully cross-fitted coupling
- **Genotype** (`results/step15/genotype/`, now also copied to `results/step10/`): the three seed-independent
  windows reproduce the previous results exactly (max |Δg| = 0.0); only the random window changed (max |Δg|
  0.8). Random window: AUC 0.57 [0.41, 0.74], p = 0.21; pooled bias shift −0.70. Nominally significant tests:
  16 of 128 (6 first window, 2 sessions 5–8, 1 last four, 7 random); minimum q = 0.354. Bias shift negative in
  all 12 line-by-window combinations.
- **Fully cross-fitted coupling** (`results/step15/coupling_crossfit/`, prior-decodable sessions, 77 mice):
  base − synthetic 0.62 (p = 2e-5); saturated − synthetic 0.50 (p = 3e-4); saturated − synthetic with movements
  removed 0.32 (p = 0.014); 0% contrast with movements removed 0.13 (p = 0.16, n.s.); CV-selected second half
  with movements removed 0.29 (p = 0.03). Cosmos divisions (strictest test): none passes FDR (MB 0.25, p = 0.24).
- **Decomposition** (local, 130 sessions; scratch analysis): strictest test z_syn = 0.55 with the previous
  decoder; fold-wise target only 0.56 (no change); training-fold scaling only 0.39; nested λ only 0.49; all three
  0.32. The median decoder–prior correlation falls from 0.21 to 0.07. The decrease therefore reflects a weaker
  decoder (scaling under non-stationary firing and smaller training sets for λ), not leakage of choice
  information through the target's learning rate.

## 2026-12-16: cross-fitted decoder adopted as the primary coupling analysis
- Fig 5 is rebuilt from `results/step15/coupling_crossfit/` (`scripts/28_figures_v4.py`); panel A now shows the
  saturated-base Wald z and the mean synthetic Wald z per decoding quintile from the same run.
- `scripts/32_review_checks.py` now reports coupling by selection and the midbrain tests for the cross-fitted
  decoder (primary) and the previous decoder (suffix `_previous_decoder`). Cross-fitted, permutation-null
  selection (94 sessions, 62 mice): base − synthetic 0.76 (p = 4e-6); saturated − synthetic 0.69 (p = 7e-6);
  with movements removed 0.25 (p = 0.11, n.s.); 0% contrast with movements removed 0.26 (p = 0.010). Both nulls
  (78/54): 0.79 (p = 6e-6) and 0.28 (p = 0.10). Midbrain: permutation-selected 0.37 (p = 0.12); CV-selected 0.39
  (p = 0.06).
- `scripts/33_synthetic_rho_check.py --crossfit`: median |deviation| 0.07; adjusted null leaves coupling
  unchanged (base 0.60, p = 4e-5; strictest 0.32, p = 0.016).
- `scripts/34_crossfit_decomposition.py` (replaces the scratch analysis; Table S4) reproduces the decomposition.
- Manuscript: the midbrain-coupling and 0%-contrast claims are withdrawn. The midbrain keeps the decoding result
  only (q = 0.044). Abstract, Introduction, Results, Discussion, Methods and the Fig 5 caption are rewritten.

## 2026-12-16: review round 7 (text consistency, figures at print size, code availability)
- Results: midbrain value under the strictest coupling test added (z = 0.25, p = 0.24, 39 mice); the
  permutation-null and CV midbrain tests are stated as "after movement removal"; the cosmos bound is the exact
  value (all q ≥ 0.78; the step-15 summary rounds p before FDR and shows 0.80); ΔP given for both levels
  (2.2 points above the saturated base, p = 2e-4; 1.3 points after movement removal, p = 0.028); the Table S4
  re-run (p = 0.010) is distinguished from the main analysis (p = 0.014), and the Table S4 caption now applies
  this to every row.
- Fig 5C title now states that no division passes FDR (set from the data).
- All figures are drawn at print width (6.5 in, the text width) with 2-row layouts (`f13.layout`), so that
  text prints at 6–9 pt instead of about 3–4 pt; overlapping labels and legends fixed. Figures remain vector PDF.
- Code availability: MIT licence (`LICENSE`; results and figures CC BY 4.0), `CITATION.cff`; the availability
  statement now names the licence and the planned Zenodo archive. The repository is still private and must be
  made public (or archived on Zenodo) before submission.

## 2026-12-16: Zenodo archive
- Release v1.0.0 archived on Zenodo: DOI 10.5281/zenodo.25303948. Added to the code-availability statement,
  the `omidi2026code` reference, `CITATION.cff` and the README badge. The repository is public.

## 2026-12-16: review round 8 (presentation and reproducibility)
- Affiliation: Department of Neuroscience and Endocrinology, School of Biology, College of Science, University
  of Tehran, Tehran, Iran (paper, CITATION.cff, status).
- Fig 6 / Results: the behavioural split-half reliability (0.64; 0.78 after Spearman–Brown) comes from the 78 of
  the 145 neural mice with enough sessions for an odd–even split; detectable correlation 0.23 with all 145 mice,
  0.31 with the 78.
- Supplement: the later-window wording separates the two ordered windows (−0.21, −0.34) from the random window
  (−0.70); Table S4 starts on a new page.
- Code reference printed with its DOI like the other references; PDF title and author metadata set.
- README: 78,193 units from 482 sessions (473 meet the decoding criteria). `requirements.txt` pinned to the
  versions in the Methods.

## 2026-12-16: Zenodo v1.0.1
- Release v1.0.1 archived on Zenodo (DOI 10.5281/zenodo.25304666); the paper, CITATION.cff and README now cite
  this version (v1.0.0: 10.5281/zenodo.25303948).

## 2026-12-17: supervisor review (step 16, text part)
- New analyses for Kaggle (`notebooks/16_supervisor_review.ipynb`, results to `results/step16/`):
  `35_unbiased_winlose.py` (win+lose fitted on the unbiased trials, trial-count control on the first 90 biased
  trials, win-stay / lose-shift), `36_null_calibration.py` and `37_step16_summary.py` (empirical false-positive
  rates of the pseudo-session and permutation nulls, a matched-donor permutation null, first-half selection
  with second-half coupling against the synthetic null). `36` reproduces the step-15 coupling values exactly.
- Text: the logit measure cancels a constant prior shift exactly, not any prior; range of ρ across the
  sensitivity measures (−0.27 to −0.36) given in Results and the Abstract; "consistent with partial Bayesian
  reweighting" throughout; all 473 sessions reported at every coupling level (base raw 0.085, p = 0.15;
  base − synthetic 0.095, p = 0.16; saturated − synthetic 0.07, p = 0.27; strictest −0.02, p = 0.71);
  decoder comparison described as sensitivity to cross-fitting (Table S4 row "whole-session decoder");
  genotype reanalysis moved to Supplementary Note 1 (one sentence in Results, a short Discussion paragraph).
  Abstract 250 words. Title, abstract and Discussion to be finalised with the step-16 results.

## 2026-12-17: step 16 results (Kaggle) applied to the text
- Unbiased trials (207 mice): win+lose rewarded-choice weight 1.20 vs 1.32 in blocks (p = 2e−8; 1.33 on the first
  90 biased trials, p = 5e−6); ρ = 0.55 across mice (cross-split 0.46; ≈0.74 disattenuated; unbiased reliability
  0.64). Unbiased w_r vs logit sensitivity −0.21; biased w_r vs sensitivity controlling for unbiased w_r −0.28
  (p = 4e−5); reverse −0.03. The trait is described as a history-based prior applied with or without blocks.
- Null calibration: other sessions' priors declared decodable by the model-based null in 8.4% of tests (26% of
  sessions above 10%); simulated priors by the permutation null 5.5%. Matched-donor null selects 20.3% of sessions
  (permutation 20.1%).
- Coupling (saturated base, z_syn): before movement removal significant under every selection, whole session or
  first half → second half (0.36–0.67); after removal 0.33 (p = 0.031) with model-based first-half selection, 0.19–0.30
  (p = 0.068–0.17) with calibrated nulls. All 473 sessions second half n.s.
- Title changed to "Stable individual reliance on history-based priors in mice is inversely associated with sensory
  sensitivity"; abstract 240 words; Supplementary Notes 2–3 and Table S5 added.

## 2026-12-17: shorter coupling section
- Results: the coupling section is three paragraphs (main result, movements, all sessions / divisions / negative
  coupling). Selection variants, the synthetic-null adjustment, decoder cross-fitting, division details and fold
  diagnostics moved to Supplementary Note 2 with their numbers unchanged. Results 3,480 → 2,750 words; p-values in
  Results 47 → 26; manuscript 30 → 28 pages.
- Discussion: the main message is stated up front and in the Conclusion (a history heuristic whose weight each
  mouse scales partly to its sensory noise); a paragraph explains why this needs no explicit block belief; the
  midbrain subsection is merged into the decoding paragraph. Abstract 250 words.

## 2026-12-17: corrections after external review
- Supplementary Note 3 referenced in Results; cross-split directions written out; Note 1 revision-history sentence
  removed; Conclusion, Discussion opening and Abstract state an association ("inversely associated with sensory
  precision, consistent with partial Bayesian reweighting"), not a causal scaling; midbrain "narrowly" in the
  Abstract and Conclusion.
- Table S5 has both combined selections in both blocks. Whole-session model-based + permutation (step-16 donors):
  80 sessions, 0.36 (p = 0.031) after movement removal, against 78 sessions, 0.28 (p = 0.10) with the step-13
  donors; reported as borderline and dependent on the donor draw (Results, Note 2).
- New Table S6: false-positive rates of each null, whole session and first half. The permutation null is near
  nominal on whole sessions (5.5%) but liberal on half sessions (12.2%, unexplained); the matched-donor rate (7.7%)
  reflects the mismatch between random-donor test targets and target-matched donors, not miscalibration.
- Code-archive reference and CITATION.cff carry the new title; CITATION.cff version 1.0.2. DOI to be updated after
  the v1.0.2 release is archived on Zenodo.

## 2026-12-17: author list
- Four authors in the order of the supervisor's template: Hossein Omidi (1), Danial Mirzaee (1), Marzieh Ramezani
  Farani (2,*), Yun Suk Huh (2,*); affiliation 2 = NanoBio High-Tech Materials Research Center, Inha University.
  Corresponding authors M. Ramezani Farani and Y. Suk Huh. Acknowledgements and competing interests in the plural.

## Author ORCIDs and Zenodo v1.0.2 (2026-12-17)

- Title page of the manuscript and supplement: ORCID line with author initials (HO, DM, MRF, YSH),
  following the format of the supervisor's sample.
- Zenodo: version 1.0.2 DOI 10.5281/zenodo.25331191; concept DOI (all versions) 10.5281/zenodo.25303947.
  Data and code availability, `refs.bib`, `CITATION.cff` (version DOI and ORCID) and the README badge
  (concept DOI) updated.

## External check of the v1.0.2 PDFs (2026-12-17)

- Table S2: in 6 of 128 rows the percentile bootstrap CI excludes zero although the permutation
  p >= 0.05 (e.g. random 4 / all mutants / alpha_a: g = -0.33, CI [-0.53, -0.08], p = 0.28; two
  mutants with very low rates, group medians nearly equal). No row has p < 0.05 with a CI that
  includes zero. Values match `results/step10/genotype_effects.csv`; caption now states that
  inference rests on p and q and explains the six rows.
- Main text now cites Fig. S2 and Table S2 next to Supplementary Note 1.
- Note 2: "we do not know why" replaced by "the source of this inflation on half sessions remains unclear".
- `xurl` added so the long Zenodo URLs break cleanly.
- Fig. 5B: solid separators between the Wald z and z_syn columns; caption updated.
- Checked and unchanged (PDF text-extraction artefacts): negative signs in the abstract and Results
  (-0.35, -0.27 to -0.36), alpha_r medians in Note 3, and the Steinmetz et al. (2019) DOI.

## ORCIDs of the corresponding authors (2026-12-17)

- Title pages and README: ORCID 0000-0002-4184-5670 (MRF) and 0000-0003-1612-4473 (YSH).

## Writing checklist fixes (2026-12-18)

- Introduction: explicit novelty sentence before the summary of findings.
- Seven recent references added (2023-2025), each checked against Crossref: Zorowitz & Niv 2023,
  Karvelis et al. 2023, Le et al. 2023, Gupta et al. 2024, Syeda et al. 2024, Hasnain et al. 2025,
  IBL 2025 (reproducibility). Cited in the Introduction, Discussion and Methods (45 references).
- Discussion: "they establish that prior reliance combines a component that tracks sensory noise"
  softened to association wording.
- One name for the pseudo-session null: "model-based (pseudo-session) null" at first mention,
  "model-based null" afterwards (abstract, introduction, methods, discussion, Fig. 4 caption).

## Code-review fixes (2026-12-18)

- (a) Ideal observers now analysed with the mouse pipeline (`scripts/29_round4_checks.py`, section A2):
  IBL-like sessions (90 unbiased trials, 0.2/0.8 blocks of 20-100 trials), win+lose w_r fitted on the
  biased trials, lapse-corrected logit sensitivity; five seeds per condition. Log-log slope of w_r on
  logit sensitivity for observers differing only in sensory noise: +0.06 (kappa 0.5), +0.03 (kappa 1;
  median w_r 1.22 vs 1.32 in the mice), -0.01 (kappa 2), -0.07 (deterministic; range -0.08 to -0.07);
  decision noise only +1.05. With the true-prior coefficient instead of w_r: -0.02 to -0.26. Mice:
  -0.11 [-0.16, -0.06], cross-split corrected -0.16. The earlier comparison (-0.03 to -0.24) used the
  true-prior coefficient and contrast-coefficient sensitivity, not the mouse pipeline. Text changed
  from "within the range of / consistent with partial Bayesian reweighting" to "in the Bayesian
  direction but steeper than ideal observers" (abstract, introduction, results, discussion, conclusion,
  methods, README).
- (b) Table S6: 433 sessions / 142 mice have donor-based FPRs (40 sessions lack long enough donors);
  fraction of sessions above 10% now computed on valid sessions (29/8/12/40/26/30%, was 26/7/11/37/24/27%).
  `scripts/37_step16_summary.py` fixed; summary regenerated.
- (c) Movement regression is fitted on whole sessions (label-free). Results, Methods and Limitations
  now say so; the cross-fitting claim is restricted to priors, choices and outcomes.
- (d1) Reliability correction of the cross-split correlation now uses the same 150 mice for both
  reliabilities (`scripts/26_sensitivity_logit.py`, new `--measures` option): -0.422 -> -0.416
  (text "about -0.42" unchanged; w_r half reliability 0.715 instead of 0.694 from 220 mice).
- (d2) Reliability of w_r after regressing out perseveration together with all covariates: 0.75
  (was reported as 0.76 without perseveration). Fig. 3D third bar and text updated.

## Statistical-review fixes (2026-12-18)

- Mouse slope against each ideal observer (`scripts/29_round4_checks.py`, new section A3; 10,000
  bootstrap samples over mice): mouse -0.113 [-0.158, -0.063]. Difference from kappa = 1 (prior weights
  matched to the mice) -0.144 [-0.189, -0.094], p < 1e-3; from kappa = 2 -0.106, p < 1e-3; from the
  near-deterministic observer (kappa = 50, median w_r 2.43) -0.039 [-0.084, 0.011], p = 0.12. The claim
  is now "steeper than ideal observers with matched prior weights"; "beyond what Bayesian reweighting
  predicts" removed from the abstract. "Noiseless" renamed "near-deterministic (kappa = 50)".
- New fig. S3 (`scripts/28_figures_v4.py --only figS3`): mice, ideal observers through the mouse
  pipeline, and slope comparison. Points saved to `results/step14/round4/{mouse_scaling_points,
  ideal_observer_points}.csv`. Section A2 values reproduced exactly.
- Cross-fitting wording: the learning rate of the training target is fitted without the test fold,
  but the history traces keep the session's full temporal sequence, so training trials just after a
  test fold carry a decaying trace of that fold's choices. "Fully cross-fitted" changed to
  "cross-fitted"; Results, Methods, Limitations and Table S4 updated.
- First-half selection: the decoding target used for selection has its learning rate fitted on the
  whole session. "Independent" / "cross-validated" selection renamed "first-half selection";
  stated in Methods and Limitations.
- Selection fractions (`scripts/37_step16_summary.py`, section B) now use the 433 sessions where all
  nulls could be tested: matched 22.2%, permutation 21.9%, model-based 27.3% (was 20.3/20.1/27.5% of 473).
- Results: "in a quarter of the sessions" -> "in 29% of the sessions" (Table S6). Fig. 3D caption:
  150 mice; 149 with all covariates.
- Reproducibility paragraph lists the 10,000 bootstrap resamples for the mouse versus ideal-observer
  slope comparisons. Fig. 5B label "+ CV selection" renamed "+ first-half selection"
  (`scripts/28_figures_v4.py --only fig5`). Science Advances cover letter: "with a temporally
  calibrated null and movement control, only midbrain decoding survives correction".
- Science Advances version: abstract gives effect sizes (split-half reliability 0.76-0.87, rho =
  -0.35) and limits the coupling claim to decodable sessions (150 words). The combined review PDF
  is joined with pypdf, which keeps the supplement's internal links (pdfunite dropped them). The
  journal bibliography style prints the DOI of preprints. Supplementary tables S3 to S6 each start
  on a new page with their title (both supplements).
- Science Advances cover letter rewritten on one page: motivation paragraph, three findings with
  effect sizes (Bayesian direction but steeper than matched ideal observers; calibrated nulls and
  movement control; coupling not separable from movements), fit to the journal, ethics, GitHub and
  Zenodo concept DOI, declarations, and a signature block on behalf of all authors.
- Release v1.0.3 archived on Zenodo (DOI 10.5281/zenodo.25371410). The code reference
  (`omidi2026code`, both reference lists), Data availability, CITATION.cff, README and the project
  report now cite version 1.0.3; the cover letter and README badge use the concept DOI.
- Reference review: Lak et al. 2020 and Roy et al. 2021 pages 700-711.e6 and 597-610.e6; Noel et
  al. 2025 author order as published (IBL after Benson); Lauwereyns et al. 2002 (caudate) replaced by
  Sato & Hikosaka 2002 (SNr) with a more precise primate SC/SNr sentence; Findling et al. 2025 now
  described accurately (Bayes-optimal prior decodable in at least 20-30% of regions; history-based
  priors need an approximate null), in the Introduction, Results and Discussion (both versions).
- Funding (NRF Brain Pool and Basic Science Research Programs; KEITI) and CRediT author
  contributions added (both versions). Science Advances title page shows the short title.
