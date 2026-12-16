# Figures

Current figures are in `figures/` (PNG at 300 dpi and PDF). They are built from the result files in `results/`
in seconds, without downloads:

```bash
python scripts/28_figures_v4.py --out figures
```

`scripts/28_figures_v4.py` reuses helpers from `scripts/24_figures_v3.py`, which in turn reuses
`scripts/13_figures.py` and `scripts/20_figures_v2.py`. Those earlier scripts produced superseded figure versions
(v1–v3) that remain available in the git history.

The full captions are in `paper/sections/figures.tex` (main figures) and `paper/supplement.tex` (Figs S1–S2).
All main-figure behavioural parameters come from the win+lose model; p-values are two-sided and computed at the
mouse level unless stated otherwise.

| File | Figure | Content |
|---|---|---|
| `fig1_models` | Fig 1 | Mice use a history-based prior: block tracking, cross-validated model comparison, best model per mouse, win+lose parameter recovery |
| `fig2_traits_ceiling` | Fig 2 | Prior weight is a stable, continuous trait: odd/even estimates, reliability vs noise ceiling, unimodal distributions |
| `fig3_trait_sensitivity` | Fig 3 | Prior weight scales inversely with sensory sensitivity (logit space): perseveration, sensitivity, raw/partial/cross-split correlations, reliability after controls |
| `fig4_encoding_four_tests` | Fig 4 | Pre-stimulus prior signals under four tests (model vs permutation null × with/without movement removal); Cosmos divisions; null calibration |
| `fig5_coupling_misspecification` | Fig 5 | The neural prior predicts choices beyond the behavioural model: synthetic null, saturated base, divisions, fold decomposition of negative coupling |
| `fig6_reliability_decomposition` | Fig 6 | Individual brain–behaviour links are not testable: neural reliability, behavioural reliability, observable-correlation ceiling |
| `figS1_recovery` | Fig S1 | Model and parameter recovery |
| `figS2_genotype` | Fig S2 | Autism-model lines with matched experience |
