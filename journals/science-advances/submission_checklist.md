# Science Advances submission checklist

## Requirements and status
| Requirement | Limit | This version | Status |
|---|---|---|---|
| Full title | ≤135 characters | 107 characters | ✅ |
| Short title | ≤50 characters | "Prior reliance and sensory sensitivity in mice" (46) | ✅ (enter in the form) |
| Abstract | ≤150 words, one paragraph | 148 words (space-based count; with ρ and reliability values) | ✅ |
| Article length | ≤15,000 words | about 7,000 words of main text | ✅ |
| Figures + tables | ≤10 combined | 6 figures + 1 table = 7 | ✅ |
| References | ≤80, numbered | 45, numbered | ✅ |
| Supplementary references | combined with main references | supplement cites main reference numbers only | ✅ |
| Author contributions | required | CRediT roles with initials | ✅ |
| Competing interests | required | none declared | ✅ |
| Funding | required | NRF Brain Pool and Basic Science Research Programs; KEITI | ✅ (check the Brain Pool grant number) |
| Data availability | required | IBL data, GitHub, Zenodo | ✅ |
| Animal ethics | applicable | secondary analysis of public IBL data; stated in Methods and cover letter | ✅ |
| Limitations in Discussion | required | "Limitations" subsection | ✅ |
| Supplementary PDF | ≤25 MB | under 1 MB | ✅ |
| Combined review PDF | required | `combined_review.pdf` | ✅ |
| Cover letter | required | `cover_letter.pdf` | ✅ |
| Graphical abstract | not permitted in abstract | none | ✅ |
| ORCID | first and corresponding authors | all four authors listed | ✅ |

## Submission form items
- Short title: Prior reliance and sensory sensitivity in mice
- One-sentence teaser (draft, check the current length limit in the form):
  "Mice differ stably in how much they lean on recent rewards, and mice with noisier perception lean on them more."
- Keywords (draft): perceptual decision-making; Bayesian prior; individual differences;
  sensory sensitivity; mouse behaviour; neural decoding; International Brain Laboratory.
- Subject area: Neuroscience.

## To complete before submission
1. ~~Author contributions~~ Done (CRediT roles).
2. ~~Funding statement~~ Done. Check the Brain Pool number "RS-202525404986" (NRF numbers usually read RS-YYYY-NNNNNNNN).
3. Five suggested reviewers (name, institution, email), with no conflicts of interest.
4. ~~Make a final Zenodo release and update the version DOI~~ Done: release 1.0.3,
   DOI 10.5281/zenodo.25371410 (`refs.bib`, `CITATION.cff`, README). Later releases need no
   change: the cover letter uses the concept DOI 10.5281/zenodo.25303947.
5. Complete the editorial-policy declarations in the submission form.
6. Rebuild with `./build.sh` and upload `combined_review.pdf` and `cover_letter.pdf`.

## Notes
- British spelling is used throughout, as in `paper/`.
- Journal names are written in full; International Brain Laboratory papers list the first
  authors followed by "et al." as in the original records.
- After acceptance, the journal asks for separate source files (LaTeX, figures) in its own
  production format.
