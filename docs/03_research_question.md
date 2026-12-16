# Step 3: Evaluating and refining the research question

> Historical planning note. The final questions and results are in `00_status.md` and `paper/`.

## Initial question
> "Do mice differ in how fast they update their prior information? Can they be divided into a few groups?
> And do mice that update faster have higher firing rates in some brain areas?"

## Suitable database: IBL Brain-Wide Map ✅
This dataset was practically built for this question:
- **Task:** the mouse reports the side (left/right) of a grating. The probability of each side switches
  between **20:80** and **80:20** in blocks of trials (about 20 to 100 trials) with **no cue** for the switch.
  The mouse must therefore learn and update the prior from experience.
- **Zero-contrast trials:** there is no sensory information on these trials, so the choice directly reveals
  the mouse's prior.
- **Data volume:** about 620,000 neurons, 139 mice, 12 laboratories, more than 200 brain regions (Nature 2025).
- **Access:** free with `ONE-api`. Behavioural data are only a few megabytes and run on a laptop.

## Is there a real gap? Yes
- Findling et al. (Nature 2025) showed that the prior is decodable in many brain regions, but the analyses
  were at the level of the **population of mice**, not **individual differences**.
- An SfN abstract (2021) by Findling, Dayan and Pouget reported large between-mouse variability in strategy,
  but did not relate it to **neural data**.
- Ashwood et al. (2022) showed that mice switch between strategies **within a session**. This is a
  within-subject analysis and does not address the speed of prior updating.
- We found no study relating **each mouse's prior-updating speed** to **that mouse's neural activity**.

---

## Three critical points and solutions

### 1. "Updating speed" must be defined precisely
Two complementary approaches:
- **Model-based:** fit a learning model per mouse, e.g.
  `prior(t+1) = prior(t) + α · (outcome(t) − prior(t))`
  where α is the learning rate, or the action-kernel and stimulus-kernel models used in Findling 2025.
  The learning rate α (or time constant τ) is the "speed".
- **Model-free:** after each block switch, the number of trials until the choice bias on zero-contrast trials
  reaches half its final value (half-life).

If the two agree, the result is much stronger.

### 2. First of all: is it a "stable trait"?
If a mouse's α varies a lot across sessions, individual differences are meaningless. So:
- Split each mouse's sessions in two halves (e.g. odd and even sessions) and measure **test–retest
  reliability (ICC)**.
- **Control confounds:** laboratory, sex, training duration, lapse rate, task engagement (GLM-HMM) and
  sensory precision (psychometric slope).

This step needs only behavioural data, takes one or two weeks and is the project's Go/No-Go decision.

### 3. "Higher firing rate" is a weak measure
Problems:
- Each mouse was recorded in **only a few regions**, so each region has few mice.
- Firing rates across animals depend on probe placement, spike-sorting quality and neuron types, so direct
  comparisons between animals are noisy.
- Theoretically, a higher firing rate does not necessarily mean faster updating.

**Proposed alternative (more interesting and novel):** compare **neural updating speed** with **behavioural
updating speed**:
- In each session, decode the prior from **pre-stimulus** activity.
- Measure how fast this neural representation changes after a block switch (τ_neural).
- Test: does τ_neural correlate with τ_behavior **of the same mouse**? In which regions?
- Methodological note: to avoid circularity, τ_neural should be measured against the **true block**, not
  the model-estimated prior of the same mouse.
- Firing rate and its change after a block switch can be kept as a **secondary analysis**.
- **Statistics:** mixed-effects models with random effects for region, laboratory and mouse; permutation
  tests; multiple-comparison correction (FDR).

### On "dividing into groups"
Variation may be **continuous**, not discrete. So the question should be "continuous or discrete?"
- **Tools:** Gaussian mixture model with BIC, dip test and silhouette.
- **A more natural grouping:** per-mouse model comparison (Bayes-optimal vs action-kernel vs
  stimulus-kernel) and grouping by **strategy**.
- Either outcome (discrete or continuous) is publishable.

---

## Refined version

### Proposed title
*Individual differences in prior-updating speed in mice and their brain-wide neural correlates*

### Questions
- **Q1:** Is prior-updating speed a **stable individual trait** in mice?
- **Q2:** Is between-mouse variation **continuous**, or do mice fall into **discrete groups/strategies**?
- **Q3:** Is behavioural updating speed reflected in the **speed or strength of updating of the neural
  representation of the prior** in specific brain regions?

### Hypotheses
- **H1:** the prior learning rate has significant between-session reliability (ICC > 0.5).
- **H2:** mice fall into two or more strategy groups. Competing hypothesis: a continuum.
- **H3:** in regions that encode the prior more strongly, τ_neural correlates positively with τ_behavior.

### Work plan
1. **Behavioural pilot (1–2 weeks):** download trial tables, fit α per mouse, measure reliability → Go/No-Go
2. **Clustering and model comparison** (Q2)
3. **Neural analysis:** decode the pre-stimulus prior, extract τ_neural and relate it to behaviour (Q3)
4. **Write the paper**

## References
- Findling et al. (2025), Brain-wide representations of prior information in mouse decision-making, Nature — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12408363/
- IBL (2025), A brain-wide map of neural activity during complex behaviour, Nature — https://repository.cshl.edu/id/eprint/41978/
- Ashwood et al. (2022), Mice alternate between discrete strategies during perceptual decision-making — https://collaborate.princeton.edu/en/publications/mice-alternate-between-discrete-strategies-during-perceptual-deci/
- Findling, Dayan & Pouget (SfN 2021), between- and within-subject variability — https://is.mpg.de/publications/item_3353178
- Encoding priors in the brain: an RL model for mouse decision making — https://arxiv.org/pdf/2112.05816
