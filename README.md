# Stable individual reliance on history-based priors in mice is inversely associated with sensory sensitivity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25303947.svg)](https://doi.org/10.5281/zenodo.25303947)

Do individual mice differ stably in how much they rely on learned priors? Do these differences follow the
precision of their sensory evidence, as Bayesian theory predicts? And how is the prior expressed in brain-wide
neural activity before a decision? This repository holds the complete analysis code, intermediate results,
figures and manuscript of a secondary analysis of the open data of the International Brain Laboratory (IBL):
4,590 behavioural sessions from 316 mice and 78,193 Neuropixels units from 482 sessions (473 sessions from 145 mice met the decoding criteria).

Main findings:
- The weight a mouse places on its history-based prior (recently rewarded choices) is a reliable, continuous
  individual trait (split-half reliability 0.76–0.87), distinct from outcome-blind perseveration, independent of
  laboratory, and expressed, slightly more weakly, even on unbiased trials without blocks.
- Prior weight is inversely associated with sensory sensitivity in logit space (ρ = −0.35; cross-split −0.33),
  in the Bayesian direction but more steeply than ideal observers with matched prior weights that differ only in sensory noise; most of its
  variance is independent of sensitivity.
- Model-based (pseudo-session) null distributions lack the slow structure of real priors and inflate brain-wide decoding.
  Under a calibrated null with uninstructed movements removed, only midbrain decoding survives correction.
  A fully cross-fitted decoded prior predicts upcoming choices beyond a saturated behavioural model under every
  session selection, but this coupling cannot be separated from movements or localised to any division.
- Single-session neural measures are too unreliable to test individual brain–behaviour relations.

Project status: `docs/00_status.md`.

## Layout
| Path | Content |
|---|---|
| `paper/` | Manuscript (LaTeX): `main.tex`, `sections/`, `supplement.tex`, `refs.bib`, compiled PDFs |
| `journals/` | Journal-specific versions of the manuscript (`science-advances/`); `paper/` stays unchanged |
| `figures/` | Current figures (PNG and PDF), built by `scripts/28_figures_v4.py` |
| `src/priorspeed/` | Library: IBL data access, behavioural models, decoding, neural and video helpers, statistics |
| `scripts/` | Numbered analysis steps (`01`–`37`) and `push_results.py` |
| `notebooks/` | Kaggle notebooks that run the heavy steps; `kaggle_runner_cell.py` runs any of them |
| `results/` | Outputs of every step (`pilot01`, `step02`–`step16`, `review`, `neural`) |
| `reports/` | Project report (`project_report.pdf`, version 7) and its build script |
| `docs/` | Status, results log, analysis plan, Kaggle guide, figure guide, reference check |

## Analysis steps
| Steps | Scripts | Content |
|---|---|---|
| Behaviour | `01`–`07` | Download trial tables; fit models; reliability; model comparison and recovery; subject metadata and genotype groups |
| Neural | `08`–`12` | Spike extraction; prior decoding; brain–behaviour link; trial-level coupling; robustness |
| Revision | `14`–`27` | Noise ceiling and covariates; genotype with matched experience; neural nulls; movement controls from video; sensory sensitivity; misspecification tests; coupling after movement removal |
| Checks | `29`–`34` | Ideal-observer scaling, logit covariate, midbrain nuclei; weight-rate bootstrap; leave-one-lab-out sensitivity relation; review checks; synthetic-null check; decoder decomposition |
| Supervisor review | `35`–`37` | Win+lose model on the unbiased trials and win-stay / lose-shift; calibration of the decoding nulls and a matched-donor permutation null; first-half selection with second-half coupling (Kaggle notebook `16`) |
| Figures | `13`, `20`, `24`, `28` | Figure versions v1–v4; `28` builds the current set |

## Quick start
```bash
pip install -r requirements.txt
python scripts/01_download_trials.py --out data
python scripts/02_fit_behavior.py --trials data/all_trials.parquet --out results
python scripts/03_summarize.py --results results
```
The heavy neural steps run on Kaggle; see `docs/04_kaggle_setup.md`. Figures can be rebuilt from the committed
results in seconds:
```bash
python scripts/28_figures_v4.py --out figures
```
Manuscript:
```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Data
All data are publicly available from the International Brain Laboratory (https://www.internationalbrainlab.com)
through `ONE-api` and the public IBL S3 bucket.

Authors: Hossein Omidi¹, Danial Mirzaee¹, Marzieh Ramezani Farani²*, Yun Suk Huh²*

¹ Department of Neuroscience and Endocrinology, School of Biology, College of Science, University of Tehran,
Tehran, Iran. ² NanoBio High-Tech Materials Research Center, Department of Biological Sciences and Bioengineering,
Inha University, Incheon, Republic of Korea. * Corresponding authors.

ORCID: 0009-0005-1262-1263 (HO), 0009-0000-3681-6771 (DM), 0000-0002-4184-5670 (MRF),
0000-0003-1612-4473 (YSH).

Archived on Zenodo: version 1.0.2, https://doi.org/10.5281/zenodo.25331191; all versions (concept DOI),
https://doi.org/10.5281/zenodo.25303947.

Code and analyses: Hossein Omidi.

## Licence
Code: MIT (`LICENSE`). Derived results and figures: CC BY 4.0. IBL data remain under the IBL terms.
Citation metadata: `CITATION.cff`.
