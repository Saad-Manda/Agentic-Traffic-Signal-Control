# 031 — Word report in the Report_Template design

**Date:** 2026-11-18 · **Phase:** 9.1 · **Type:** report

## What
Rebuilt `report/report.docx` from the LaTeX source in the design of `report/Report_Template.docx`
(the Google Docs report template the user supplied). It has the same text, numbers, tables, figures,
equations and references as `report/report.pdf`.

## Why
The user wants the report as a .docx in the template's design. The earlier export (030) used a plain
Times layout.

## How
- User decisions (asked first): no cover photo, keep the template look but tighten it to stay within
  15 pages, A4, and the course line "Machine Learning Project Report · Problem Statement 16: Agentic
  Artificial Intelligence".
- Rebuilt the LaTeX in the scratchpad for `main.aux` (label numbers) and `main.bbl` (references).
- Flattener script: inlines `\input`, replaces `\res` with values from `generated/numbers.tex` and
  `\cref` with "Section 3.4" / "Eqs. (3.2), (3.3) and (3.5) to (3.7)" (taken from the aux file). It
  also turns citations into IEEE `[n]`, numbers the headings (appendix = A) and captions by hand,
  writes simple numeric math (e.g. 295.4 ± 1.1, 3 × 4) as plain text, and records table midrule
  positions and equation numbers.
- Algorithm 1 is rendered with pdflatex to a PNG. The PDF figures are converted to PNG at 250 dpi.
- pandoc 3.9 with the template as `--reference-doc` keeps the template's styles, gold header/footer
  rules, page numbers and embedded fonts (Economica, Open Sans).
- python-docx post-processing:
  - Page: A4, margins 1.8 cm.
  - Text: Open Sans 9 pt body, gold rule under chapter headings, brown Heading 3, captions at
    8 pt, bold labels.
  - Title block copied from the template's first page.
  - Tables: booktabs rules and column widths fitted to their content.
  - Equations: centred in a borderless row with the number right-aligned.
  - Contents, list of figures and list of tables are real Word TOC fields. The two lists use hidden
    TC entries, so they keep the short captions. Their page numbers are pre-filled from a
    LibreOffice render, and `updateFields` makes Word refresh them when the file opens.
  - Missing content types (ttf/png/jpg) added, and the schema order fixed (math `nor`/`sty`,
    `count`/`mcJc`, `updateFields` position).
- Checks:
  - The docx skill validator passes.
  - The LibreOffice render (with the template fonts) is 14 pages, and the page numbers stay the same
    on a second pass.
  - A word/number comparison against the LaTeX PDF found no missing body text. The only
    differences are text inside the figures and the algorithm, which are images in Word.

## Result
`report/report.docx`, 14 pages in LibreOffice. Word's layout differs slightly, so the count in Word
may be 14–15. Word may ask to update the fields when the file opens; answer Yes. In LibreOffice,
roman labels inside equations (ReLU, Huber, max) look italic. Word shows them upright.

**Black text and lines (same day, user request).** The user chose to keep the figures in colour.
Every other colour was set to black: the gold rule images in the header, footer and title block
(recoloured PNGs), the rule under chapter headings, the brown sub-headings and links, and the grey
course line, subtitle, captions and title info. A final pass sets every `w:color` in the document,
styles, headers and footers to `000000`. The file is still 14 pages, the page numbers are unchanged
and the validator passes.

## Files changed
| File | Action | What changed | Why |
|---|---|---|---|
| `report/report.docx` | created (committed 30 Nov) | Word report in the template design, 14 pages; all colours except the figures set to black | user request |
| `report/Report_Template.docx` | unchanged (untracked, added by the user) | — | design source |
| `worklog/031-…`, `worklog/README.md` | created / modified | this entry and its index row | work log rule |

## Commits
- `06a3c9e` docs(worklog): this entry.
- 30 Nov: `report/report.docx` committed at the user's request (reverses the 030 choice to keep
  Word exports out of the repo). `report/Report_Template.docx` stays untracked.

## Next
User review in Word. The conversion scripts (`flatten.py`, `post.py`, `build.sh` and helpers) are
in the session scratchpad only. Move them into `scripts/` if the .docx has to be rebuilt after later
text edits.
