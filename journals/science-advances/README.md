# Science Advances version

This folder holds the manuscript adapted to the *Science Advances* author guidelines
(Research Article). The journal-neutral manuscript in `../../paper/` is frozen; every
journal-specific change is made here only.

## Files
| File | Content |
|---|---|
| `main.tex` | Main text: title page, 149-word abstract, Introduction, Results, Discussion, Materials and Methods, figures, References and Notes, Acknowledgments, Supplementary Materials list |
| `sections/`, `tables/` | Copies of the sections and tables from `paper/`, edited for this journal |
| `supplement.tex` | Supplementary Materials (Text S1 to S3, figs. S1 and S2, tables S1 to S6); cites the main reference list |
| `refs.bib`, `sciadv.bst` | References and a numbered bibliography style in the journal format (all authors, full journal names, bold volume) |
| `cover_letter.tex` | Cover letter to the editors |
| `build.sh` | Builds all PDFs and the combined review PDF |
| `submission_checklist.md` | Journal requirements, their status, and items still to be completed |

## Build
```bash
cd journals/science-advances
./build.sh
```
The script compiles `main.tex` with BibTeX, writes `refnums.tex` (the reference numbers
used by the supplement), compiles `supplement.tex` and `cover_letter.tex`, and joins the
main text and supplement into `combined_review.pdf`. Figures are read from `../../figures/`.

## Changes from `paper/`
- Abstract shortened to one paragraph of 149 words.
- Section order: Introduction, Results, Discussion, Materials and Methods; unnumbered headings.
- Numbered references in parentheses; heading "References and Notes"; journal reference style.
- Supplementary material referred to as "Supplementary Text S1", "fig. S1" and "table S1".
- Panel labels in figure captions written as (**A**).
- Acknowledgments with Funding, Author contributions, Competing interests, and Data and
  materials availability paragraphs; Supplementary Materials list at the end of the main text.
- Supplement restructured to the journal layout, with no reference list of its own.
