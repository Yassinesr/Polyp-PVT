# LaTeX kit for the paper

- `main.tex`: full draft (27 Dec 2026). The prose was written from the claims' safe versions and the reports in `research/reports/`, then fact-checked against them sentence by sentence; each paragraph carries a `% Source:` comment naming its reports. Body exactly 8 pages, the 31 references on pages 9-10, all cited in the text. Builds without warnings or overfull lines.
- Tables, equations and figures are those of the 26 Dec skeleton, with two changes:
  - Eq. 1 (the orientation index) now has a label, as do Eqs. 2-5, and the text refers to them with `\eqref`.
  - Table 4, plain flips, ETIS: 80.4 became 80.3. The six `PVT_FLIP1` ETIS scores in `evidence/runs/pvt_flips_summary.txt` average 0.80347; vanilla 78.61 + 1.73 also gives 80.34. The skeleton's 80.4 has no source found.
- `references.bib`: 31 entries.
  - Added 27 Dec: `guo2020kdcl` and `zhu2023goodstudent` (label-chosen targets in distillation, the closest precedents to FCT's upright pull, from the novelty notes). Zhu et al.'s author initials are not from a checked source.
  - Venue names are abbreviated (e.g. "MICCAI 2019", "ICCV", "IEEE Trans. Med. Imaging") so that the references fit two pages.
  - SCT and Consisaug pages added from the novelty notes. Still missing: volume, pages or DOI for `dong2023polyppvt`, `ali2023polypgen`, `cohen2016gcnn`, `rahman2023cascade`, `zhu2025hgm`, `wang2024plckd`, `sanchezperalta2020augmentation`, `lenc2015equivariance`, `hoffer2020batchaug`. Complete them from the publisher pages.
- To check before submission:
  - `wang2026leftright` is described from its title only, and `guo2019thesis` and `guo2020polypfcn` are cited only as evaluation studies; nobody here has read them.
  - The recipe audit ("14 of 20 official recipes flip") is recorded only in `research/state.md`; it has no report or evidence file.
  - The framing follows DEC-38 and the claims' safe versions; DEC-25 (paper framing) is still "to confirm".
- `fig1_bias_example.pdf`, `fig2_method.pdf`: how they were made is in [the figures note](../../evidence/figures/README.md).
- `llncs.cls`, `splncs04.bst`: Springer's generic LNCS files. Replace them with the official MICCAI 2027 template.

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
