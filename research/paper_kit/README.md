# LaTeX kit for the paper

- `main.tex`: skeleton with the final tables, equations and figures; every `\todo` marks text to write. About 2,900 words, abstract included, fill exactly 8 pages (test build, 26 Dec 2026). A full draft of 27 Dec was removed on 28 Dec at the author's request; it remains in the git history (14487a7c8).
- Table 4, plain flips, ETIS is 80.3: the six `PVT_FLIP1` scores in `evidence/runs/pvt_flips_summary.txt` average 0.80347.
- `references.bib`: 31 entries, venue names abbreviated so that they fit two pages.
  - `zhu2023goodstudent`: the author initials are not from a checked source.
  - Volume, pages or DOI are still missing for `dong2023polyppvt`, `ali2023polypgen`, `cohen2016gcnn`, `rahman2023cascade`, `zhu2025hgm`, `wang2024plckd`, `sanchezperalta2020augmentation`, `lenc2015equivariance`, `hoffer2020batchaug`.
- `fig1_bias_example.pdf`, `fig2_method.pdf`: how they were made is in [the figures note](../../evidence/figures/README.md).
- `llncs.cls`, `splncs04.bst`: Springer's generic LNCS files. Replace them with the official MICCAI 2027 template.

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
