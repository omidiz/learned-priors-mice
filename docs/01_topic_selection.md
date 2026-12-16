# Step 1: Topic selection, research question and research gap

> Goal: a computational neuroscience paper that can be done entirely at home, using only open data
> and an ordinary laptop.
>
> Historical planning note. The project eventually followed a different topic (individual differences
> in prior use in the IBL data; see `03_research_question.md`).

---

## Selection criteria

1. **Free, ready-to-use data** (no laboratory needed)
2. **Runs on a laptop** (16 GB RAM, no heavy GPU)
3. **A real gap** in the 2024–2026 literature (not a repeated topic)
4. **A falsifiable question** whose outcome is publishable either way (positive or negative)

---

## Option A (main proposal)

### Proposed title
*Does the aperiodic exponent of the LFP track excitation–inhibition balance? A cell-type-resolved test
in mouse visual cortex*

### Background
- Gao et al. (2017) proposed that the slope of the power spectrum (1/f) indexes the excitation-to-inhibition
  (E/I) ratio.
- The measure is now used as an "E/I marker" in thousands of EEG/MEG papers (autism, ageing,
  schizophrenia, anaesthesia).
- Recent evidence is mixed: in mice, DREADD inhibition of PV neurons changed the slope *against* the
  prediction, and new simulations show that the slope does not necessarily predict the E/I conductance ratio.

### Research gap
Almost no study has compared the LFP slope **directly** with the simultaneous activity of **identified**
neurons (excitatory vs PV/SST/VIP inhibitory, via optotagging) across **cortical layers** and **behavioural
states** (running/stationary, pupil size). The most widely used "E/I marker" has therefore not been
validated at the cellular level in vivo.

### Research questions
- **Q1:** Do temporal fluctuations of the LFP aperiodic exponent correlate with the ratio of excitatory to
  inhibitory (PV, SST, VIP) activity?
- **Q2:** Does the relation depend on cortical layer (superficial / L4 / deep)?
- **Q3:** Does it survive control for total population firing rate and arousal, or does the slope simply
  reflect arousal / firing rate?
- **Q4 (computational):** Can a simple LIF network with three inhibitory types reproduce the observed
  pattern and explain when the slope is a valid marker?

### Hypotheses (falsifiable)
- **H1:** steeper slope ↔ relatively more inhibitory activity (prediction of Gao 2017).
- **Competing H0:** the slope is mainly explained by arousal and total firing rate, not by the E/I ratio.
→ Both outcomes are publishable.

### Data (free)
| Dataset | Content | Access |
|---|---|---|
| Allen Brain Observatory – Visual Coding Neuropixels | ~58 sessions, LFP + spikes, optotagging in Pvalb/Sst/Vip-Cre mice, running speed, eye tracking | AllenSDK / AWS S3 / DANDI |
| Allen Visual Behavior Neuropixels | ~150 sessions, SST/VIP optotagging, behaviour | AllenSDK / DANDI |

The second dataset provides an independent **replication**, a strong point for reviewers.

### Methods
1. LFP spectra in time windows (e.g. 2 s) per channel / layer
2. Slope fitting with `specparam` (FOOOF)
3. Neuron identification: optotagged (PV/SST/VIP) + waveform (RS/FS)
4. Mixed-effects models: slope ~ E rate + I rate + arousal + layer + (1|session/mouse)
5. LIF network simulation (Brian2) with an LFP proxy

### Hardware
Laptop with 16 GB RAM; data downloaded or streamed session by session.

### Risks
- Few optotagged neurons per session → pool at the session/mouse level
- Volume conduction in the LFP → CSD or bipolar re-referencing as a supplementary analysis

---

## Option B: functional connectomics (MICrONS)

**Title:** Do function-dependent (like-to-like) wiring rules differ between V1 and higher visual areas, and
between within-area and between-area connections?

- **Data:** MICrONS (1 mm³ of V1 and AL/LM/RL; synaptic connectivity + function of the same neurons) via CAVEclient
- **Possible gap:** Ding et al. (Nature 2025) showed the general rule; systematic comparisons across areas and
  cell types are less explored.
- **Advantage:** very recent, attractive data
- **Risk:** needs a careful review of the 2025–2026 literature first; higher technical complexity

---

## Option C: representational drift across days

**Title:** How much of across-day representational drift is explained by changes in behavioural state?

- **Data:** Allen Visual Behavior 2-Photon (same cells over several days, familiar/novel images)
- **Gap:** Sadeh & Clopath (eLife 2022) showed this **within a session** with Neuropixels; the **across-day**
  version with tracked cells and the familiar/novel split is less studied.
- **Risk:** a relatively crowded field

---

## Topic set aside
- **Brain-wide intrinsic timescales with IBL data:** several direct studies were published in 2025–2026
  (Shi et al. 2025 and follow-ups), so the gap has narrowed.

---

## Next steps (at the time)
1. Final choice of option
2. Systematic literature review (30–50 key papers) and confirmation of the gap
3. One-page proposal (Aims + Hypotheses)
4. Python environment and a pilot session download
5. Pilot analysis and Go/No-Go decision

## References
- Gao, Peterson & Voytek (2017), NeuroImage — https://inc.ucsd.edu/publications/Gao-NeuroImage2017.pdf
- Can we infer E/I balance from the spectrum of population activity? — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12795805/
- Aperiodic exponent varies with vigilance state in mice and men — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11315276/
- Ding et al. (2025), Functional connectomics reveals general wiring rule in mouse visual cortex, Nature — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11981947/
- Sadeh & Clopath (2022), Contribution of behavioural variability to representational drift, eLife — https://elifesciences.org/articles/77907
- Shi et al. (2025), Brain-wide organization of intrinsic timescales at single-neuron resolution — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12407892/
