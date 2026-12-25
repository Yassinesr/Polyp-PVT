# LaTeX kit for the paper

- `main.tex`: skeleton with the final tables, equations and figures; every `\todo` marks text to write. About 2,900 words, abstract included, fill exactly 8 pages, with 29 references on 2 more (test build, 26 Dec 2026).
- `references.bib`: 29 entries. Volume, pages or DOI are still missing for some of the entries added on 26 Dec; complete them from the publisher pages.
- `fig1_bias_example.pdf`, `fig2_method.pdf`: how they were made is in [the figures note](../../evidence/figures/README.md).
- `llncs.cls`, `splncs04.bst`: Springer's generic LNCS files. Replace them with the official MICCAI 2027 template.

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
