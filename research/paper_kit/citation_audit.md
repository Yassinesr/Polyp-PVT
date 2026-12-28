# Citation audit, 28 Dec 2026

ARS `academic-paper` citation check, run on `references.bib` (31 entries). Style: LNCS numbered (`splncs04.bst`).

**How it was checked:** 26 entries by DOI or exact title at Crossref (title, authors, year, volume, pages) and 5 at the arXiv, PMLR or university repository page. No Crossref record carries a retraction or correction notice.

**Result:** every reference exists. No entry was invented.

## Errors fixed

| Entry | Was | Now |
|---|---|---|
| `zhu2023goodstudent` | Pages 11720-11730, initials only | 11686-11696, full names. The CVF copy may use other page numbers; the DOI record is followed |
| `torpmannhagen2022sct` | Author order of the arXiv version | Order of the published version |
| `xiong2024sam2unet` | arXiv 2024 | Published: Visual Intelligence 4, 2026 |
| `li2025mario` | arXiv | Published: ISBI 2025, pages 1-4 |
| `zhu2025hgm`, `zhou2023consisaug` | Conference year | Publisher's year (2026, 2024); HGM's pages and DOI added |
| `guo2020kdcl` | Initials only, no pages | Full names, 11017-11026 |
| `ali2023polypgen`, `rahman2023cascade`, `wang2024plckd`, `sanchezperalta2020augmentation`, `lenc2015equivariance`, `hoffer2020batchaug`, `cohen2016gcnn` | Pages, volume or DOI missing | Added from Crossref or PMLR |

## What the sources say (attribution)

| Source | Read | What the paper may say |
|---|---|---|
| Bortsova 2019 | Full text | **Earlier notes were wrong to call it only semi-supervised.** It has a fully supervised variant (SupTC): consistency under elastic deformations on labelled images. FCT differs by using exact flips, all three views in every step, and a stop-gradient target, not by being fully supervised |
| Segmentation Consistency Training 2022 | Full text | Fully supervised, polyps, one randomly augmented copy; flips and quarter turns are in its augmentation list |
| Guo 2020 | Sections on augmentation | States that its networks "are not rotation invariant" and averages rotated predictions; finds rotation the most useful augmentation |
| Guo 2019 (thesis) | Section 5.6.5 | Observes that rotated copies of an image give different masks |
| Sanchez-Peralta 2020 | Abstract and summary | Trains one network per augmentation, flips included |
| Left Is Not Right 2026 | Abstract, introduction, conclusion | Training flips decide which cue tells left from right in paired organs; a label-free mirrored pass detects it. Not about polyps |
| Consisaug 2023, Hoffer 2020, Lenc 2015, Cohen 2016, Wang 2019 | Abstract | Only what the abstract states |
| MARIO 2025 | Method section | 90-degree rotation consistency for point labels |
| Zhu 2023 | Full text, method | Two networks; at each pixel the more accurate prediction teaches the other |
| TCSM 2021 | Abstract | Semi-supervised; consistency under rotation and flipping |
| PLC-KD 2024 | Notes only | **Read before describing in detail** |

## Still open

- `xiong2024sam2unet`: the article number is not in the Crossref record.
- `wang2026leftright` is a preprint; check for a published version before submission.
- `guo2020kdcl` was removed from the list: its paper could not be opened, and Zhu 2023 supports the same point. 30 entries remain.
