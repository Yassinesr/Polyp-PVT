# LaTeX kit for the paper

- `main.tex`: skeleton with the final tables, equations and figures; every `\todo` marks text to write. About 2,900 words, abstract included, fill exactly 8 pages (test build, 26 Dec 2026). A full draft of 27 Dec was removed on 28 Dec at the author's request; it remains in the git history (14487a7c8).
- Table 4, plain flips, ETIS is 80.3: the six `PVT_FLIP1` scores in `evidence/runs/pvt_flips_summary.txt` average 0.80347.
- `references.bib`: 29 entries, checked on 28 Dec 2026, two more added and read on 31 Dec ([audit](citation_audit.md)).
- Settings, outline and writing order: [ARS plan](ars_plan.md). Written so far: Sections 2 to 5, reframed on 31 Dec around consistency; values in red are pending.
- `fig1_bias_example.pdf`, `fig2_method.pdf`, `fig_ceiling.pdf` (Figs. 1, 2 and 3): how they were made is in [the figures note](../../evidence/figures/README.md).
- `llncs.cls`, `splncs04.bst`: Springer's generic LNCS files. Replace them with the official MICCAI 2027 template.

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
