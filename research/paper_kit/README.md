# LaTeX kit for the paper

- `main.tex`: full draft (31 Dec 2026), led by consistency. 8 pages plus references within 2; every paragraph names its source in a comment; all references are cited.
- Plain flips, ETIS is 80.3 (no longer in a table): the six `PVT_FLIP1` scores in `evidence/runs/pvt_flips_summary.txt` average 0.80347.
- `references.bib`: 29 entries, checked on 28 Dec 2026, two more added and read on 31 Dec ([audit](citation_audit.md)).
- [Evidence map](evidence_map.md): the record behind every number, and what the paper does not use.
- [Mock review, 31 Dec](reviews/2026-12-31_mock/response_tracker.md): the review and our answers. Only items 10 and 28 (training images, warning index) have been changed in `main.tex` so far.
- Settings, argument and outline: [ARS plan](ars_plan.md). The full draft is written.
- `fig1_bias_example.pdf`, `fig2_method.pdf`, `fig_ceiling.pdf` (Figs. 1, 2 and 3): how they were made is in [the figures note](../../evidence/figures/README.md).
- `llncs.cls`, `splncs04.bst`: Springer's generic LNCS files. Replace them with the official MICCAI 2027 template.

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
