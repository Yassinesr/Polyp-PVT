> **Historical (moved here on 6 Dec 2026).** The current status is [research/state.md](../state.md); claims are in [research/claims](../claims/_index.md). Kept unchanged below except for links and path mentions of moved files.

# FCT project handover (6 December 2026)

Read this first if you are picking up the FCT work. Every number below is in a results file named next to it, except the per-direction flip gap in section 5, which is recorded only here.

---

## 1. The situation in one paragraph

FCT (flip-consistency training) is a training method for polyp segmentation, aimed at MICCAI 2027.
- **Part 1, the "views":** each training image is supervised three times per step: upright, flipped left-right, flipped upside-down.
- **Part 2:** a **consistency rule** pulls the three predictions together, with the ground-truth mask deciding which prediction moves toward which. A "lag-or-margin" weight is an add-on.

FCT beats normal ("vanilla") training on both networks tested (Polyp-PVT and PraNet-V2), most clearly on unseen hospitals (PolypGen). A chain of pre-registered dissections found:
- the gain comes from **flipping the images**, not from the consistency rule or the three-views design;
- plain random flip augmentation reproduces **76–86% of FCT's gain on unseen hospitals** (96% at FCT's compute);
- **no pre-registered test shows FCT beating plain flips.**

The paper's framing is the open decision. "FCT beats flip augmentation" is not supportable. "What makes flip-consistency training work? The flips" is.

---

## 2. Where things live, and the rules

**Repositories:**
- Experiments: `github.com/Yassinesr/Polyp-PVT`, working branch `claude/sleepy-planck-2zQ5C`. It holds all code, launchers, logs, `results/*.md`, `research/history/STORY.md` (the paper story) and `research/artifacts/FCT_tracker.xlsx` (the tracker).
- Paper: `github.com/Yassinesr/BACFR`. Its `paper/` folder is **frozen**; it was written for an older framing. Do not edit it.

**GPU server:**
- The user's machine, two 12 GB GPUs, repo at `~/projects/Polyp-PVT`, conda env `polyp-pvt`.
- Claude has no GPU. Claude writes and tests code on CPU and pushes it; the user runs it on the server.
- Results come back on a new branch per experiment. Claude verifies them, merges them into the working branch and records them in `results/*.md`.

**Standing rules:**
- **Git:**
  - Push only to `claude/sleepy-planck-2zQ5C`. No pull requests unless asked. No force pushes.
  - On the server, fetch single files with `git show origin/claude/sleepy-planck-2zQ5C:<file> > <file>`, not `git pull`.
  - Never overwrite a launcher while it is running (see section 8).
  - Never commit the server's local `Train_noaug.py`, `hosts.py` or `evidence/logs/train_log_noaug.log` with results.
  - Commit messages end with the Co-Authored-By / Claude-Session lines used throughout the history. No model names in commits.
- **Experiments:**
  - Every comparison has its rule fixed in the launcher header **before** any run is scored.
  - Every pre-registered test is reported, met or not.
- **Decisions for the user or the supervisor:**
  - Scoring any new arm on PolypGen needs the user's go-ahead.
  - The checkpoint rule (best epoch on the five test sets) is the supervisor's decision.
- **Content:**
  - No test-time tricks: no averaging over flipped inputs at inference, and no TTA in the paper.
- **Security and privacy:**
  - Two GitHub tokens were pasted into an earlier chat. Never use them; they should be revoked.
  - Keep the user's personal details out of commits and outside services.

---

## 3. Arms (run names) and recipes

| Arm (Polyp-PVT / PraNet-V2) | What it is |
|---|---|
| `PVT_VANILLA` / `PRANETV2_VANILLA` | Stock recipe, no flips |
| `S3` / `PRANETV2_S3`, `PRANETV2_S3E` | Three supervised views, no consistency (λ = 0). `S3E` is the fresh rerun of 2–3 Dec, with averaged weights and in-domain checkpoints |
| `S3RELUP` | Views + label-directed consistency (no lag-or-margin) |
| `S3LMUP` / `PRANETV2_S3LMUP` | **FCT**: views + label-directed consistency + lag-or-margin, λ = 0.5, a = 2 |
| `S3LMUP_A05/A10/A15`, `S3LMUP_L025/L10/L20`, `S3FUP` | Sweeps of a and λ; FCT without the weights |
| `PVT_VANILLA_3X` | Vanilla, 3× the epochs, no flips (compute control) |
| `PVT_VANILLA_3X_FLIP` | Vanilla, 3× epochs, random rotation ±90° + flips. **Its logs are missing** |
| `PRANETV2_FLIP3` | Random flips, three passes of *different* images per step (FCT's compute), 87 epochs, scored every 3rd |
| `PRANETV2_FLIP1` / `PVT_FLIP1` | **Plain random flips at the stock cost** (one ordinary batch per step) |
| `PRANETV2_ROT8` | Each image turned to one of 8 exact orientations (flips + quarter turns) |

**Recipes:**
- **Polyp-PVT:** AdamW 1e-4, batch 16, 99 epochs, constant learning rate, multi-scale 0.75/1/1.25, drop path 0.1, AMP.
- **PraNet-V2:** Adam, batch 8, 29 epochs, otherwise the same.
- **Training data:** 1,288 images, re-annotated (**wrong, corrected 31 Dec 2026:** the masks are the original ones; see [data](../../map/objects/data.md)). This is not the standard 1,450-image split, and the vanilla baselines were never compared with published scores.

**Hosts:**
- HGM (third network) was planned. Its status is unknown to Claude, and a council advised cutting it.
- ASGNet and SAM2-UNet were dropped earlier.

---

## 4. How results are scored

- **Pairing:** six seeds per arm, paired by seed. 95% paired-t interval, exact permutation p, seeds won (`seed_summary.py`). Numbers are Dice in percentage points (pp).
- **Test sets:** Kvasir (100), ClinicDB (62), ColonDB (380), CVC-300 (60), ETIS (196). The five-set mean is unweighted.
  - Kvasir and ClinicDB come from the training datasets ("in-domain").
  - The other three are unseen centres.
- **Four ways to pick the scored epoch** (`indomain_pick.py --compare A B`, from the logged per-epoch scores):
  - **oracle:** the best five-set epoch. This is the supervisor's rule and the one in the paper's tables, so it is optimistic.
  - **in-domain pick:** the best epoch on Kvasir + ClinicDB.
  - **last 10:** the mean of the last 10 evaluations, no pick. This is the primary rule of all December tests.
  - **last evaluation.**
- **PolypGen:** six centres, 1,411 images, never used to pick, scored on the oracle checkpoints. Those checkpoints were picked on a mean that includes three unseen sets, so PolypGen is not entirely free of picking.
  - Runs from 2 Dec onward also keep in-domain checkpoints (`--save_indomain 1`), so PolypGen can now be scored cleanly.
- **Flip gap:** 1 − Dice between the mask of an image and the flipped-back mask of its flipped copy (`flip_gap.py`).

---

## 5. Results, in order

| Date | Question | Result | Verdict | File |
|---|---|---|---|---|
| Nov | FCT vs vanilla | Polyp-PVT five-set +0.52 [+0.15, +0.90], ETIS +1.65, PolypGen +0.86 [+0.37, +1.34]. PraNet-V2 five-set +1.68 [+0.69, +2.67], ETIS +3.61, PolypGen +2.36 [+1.00, +3.71]. All 6/6 or 5/6 | FCT helps (oracle) | `DISSECTION_1288.md`, `POLYPGEN_1288.md` |
| Nov | Views alone vs vanilla | Polyp-PVT +0.37 [−0.01, +0.74]; PraNet-V2 +1.50 [+0.86, +2.14], PolypGen +2.15 [+0.55, +3.75] | The views carry ~70% / ~90% of FCT's gain | `DISSECTION_1288.md`, `PRANETV2_VIEWS_1288.md` |
| Nov | Longer training | Vanilla 3× epochs +0.00; FCT − that +0.52 [+0.08, +0.96] | Not just compute | `COMPUTE_CONTROL_1288.md` |
| Nov | Rotation+flip augmentation | −0.11 vs vanilla; views − it +0.48 [+0.10, +0.85] | Confounded by rotations, logs missing | `FLIP_BASELINE_1288.md` |
| Nov | λ and a sweeps | Five-set gains +0.33 to +0.59 across settings | Nothing to tune | `LAMBDA_SWEEP_1288.md` |
| Nov | Gradient agreement | Label direction raises it 0.22 → 0.56 (FCT 0.53) | A training-signal effect, not Dice | `research/history/STORY.md` |
| **30 Nov** | **Planned: does consistency add Dice beyond the views? (PraNet-V2)** | +0.18 [−0.32, +0.67]; PolypGen +0.21 [−0.68, +1.09] | **Not met** | `PRANETV2_VIEWS_1288.md` |
| 1–2 Dec | Room for a feature-level flip pull? Where does the asymmetry come from? | Room: GO. Origin: 71–114% inherited from the ImageNet backbone | **Feature pull cancelled** by its pre-set rule | `FEATURE_FLIP_GAP_1288.md`, `FEATURE_ORIGIN_1288.md` |
| 2 Dec | Fair epoch pick (Kvasir + ClinicDB) | Polyp-PVT FCT unseen gain +0.62 → +0.04; PraNet-V2 last 10 +3.29 [+1.83, +4.75] | Polyp-PVT's unseen-set gains depend on test-set picking | `INDOMAIN_PICK_1288.md` |
| 2 Dec | Cross-view sharpness step worth a run? | Median r +0.010 (start) / +0.141 (end), rule ≥ 0.5 | **Dropped** | `GRAD_COS_1288.md` |
| **3 Dec** | **Planned: views vs random flips at the same compute (PraNet-V2)** | −1.08 [−2.32, +0.16], 1/6 | **No difference shown**; all secondary rules lean toward random flips | `FLIP_CONTROL_1288.md` |
| 3 Dec | Unplanned: FCT vs random flips at the same compute | −0.03 [−1.04, +0.99]; random flips vs vanilla +2.44 [+1.31, +3.56] | FCT = random flips | `FLIP_CONTROL_1288.md` |
| 3 Dec | Planned: weight averaging (EMA) | Views +0.85 [−0.06, +1.75]; control −0.38 | Not met | `FLIP_CONTROL_1288.md` |
| **4 Dec** | **Planned: plain flips at stock cost vs vanilla (PraNet-V2)** | +3.01 [+2.33, +3.69], 6/6. But the fair pick gives +1.45 [−0.72, +3.62] and the oracle +1.56 [+0.66, +2.46] | **Met**, but much of the gap is vanilla's late decline | `ORIENT_1288.md` |
| 4 Dec | Planned: eight orientations vs plain flips | +0.44 [−0.62, +1.50] | No difference shown | `ORIENT_1288.md` |
| **5 Dec** | **Planned: plain flips vs vanilla (Polyp-PVT)** | +0.03 [−0.64, +0.69] | No difference shown | `PVT_FLIPS_1288.md` |
| **5 Dec** | **Planned: FCT vs plain flips (Polyp-PVT, five sets)** | +0.40 [−0.22, +1.02]; oracle +0.48 [−0.00, +0.97] | **Not met** (leans to FCT) | `PVT_FLIPS_1288.md` |
| **5 Dec** | **Planned: FCT vs plain flips on PolypGen** | PraNet-V2 +0.57 [−0.18, +1.32]; Polyp-PVT +0.11 [−0.50, +0.72] | **Not met on either** | `FCT_VS_FLIPS_POLYPGEN_1288.md` |

**PolypGen (unseen hospitals), in percentages:**

| Network | Vanilla | Plain flips | FCT | Share of FCT's gain from plain flips | FCT − plain flips |
|---|---|---|---|---|---|
| PraNet-V2 | 76.16% | 77.95% (+1.79 pp) | 78.51% (+2.36 pp) | **76%** (96% with random flips at FCT's compute) | +0.57 pp (+0.7%) [−0.18, +1.32] |
| Polyp-PVT | 82.14% | 82.89% (+0.74 pp) | 83.00% (+0.86 pp) | **86%** | +0.11 pp (+0.1%) [−0.50, +0.72] |

**Flip gap** (test mean):

| Network | Vanilla | Views | FCT | Plain flips | Random flips, FCT's compute | Eight orientations |
|---|---|---|---|---|---|---|
| Polyp-PVT | 12.47% | 7.79% | 7.47% | 8.03% | – | – |
| PraNet-V2 | 15.59% | 10.08% | 10.25% | 11.42% | 9.77% | 10.65% |

**Recorded only here: flip gap per direction, vanilla.** Computed on 3 Dec from the per-direction lines that `flip_gap.py` prints in the `*.out` files.

| Network | Seeds | Left-right flip | Upside-down flip | Difference |
|---|---|---|---|---|
| Polyp-PVT | 5 (seed 1 missing from the `.out` files) | 11.51% | 13.17% | +1.66 [+0.92, +2.39] |
| PraNet-V2 | 6 | 14.65% | 16.53% | +1.88 [+0.35, +3.41] |

- This fits ImageNet pretraining, which flips left-right only. It is consistent with that, not proven.
- The difference is not on every test set: Polyp-PVT's Kvasir and ETIS show none.
- After FCT it shrinks to +0.51 (Polyp-PVT) and +0.65 (PraNet-V2).

---

## 6. What the evidence says now

1. **The gain is orientation augmentation.**
   - On PraNet-V2, flipping explains FCT's gain on the five sets and on PolypGen.
   - On Polyp-PVT, flips help on PolypGen (+0.74 pp) but not on the five test sets.
2. **No add-on beats plain flips:**
   - the consistency rule;
   - the label direction;
   - showing all three flips in one step;
   - 3× compute;
   - quarter turns;
   - weight averaging;
   - the sharpness step.
   The intervals cap FCT's advantage over plain flips at about one Dice point, at 3.3–3.6× the training cost.
3. **The PraNet-family networks are orientation-fragile.**
   - Masks change 12–16% under a flip, more for upside-down flips.
   - The middle backbone stages keep an asymmetry inherited from ImageNet.
   - Their default recipes never flip. That holds for the PraNet / Polyp-PVT / PraNet-V2 line only: SAM2-UNet and ASGNet do flip.
4. **Picking epochs on the test sets matters.** It created Polyp-PVT's unseen-set gains, which vanish under the in-domain pick.

---

## 7. Paper status and options

**Current state of the documents:**
- `research/history/STORY.md` still tells the old story ("Let the Label Decide": label-directed consistency as the novelty). Dated notes at its top (3–5 Dec) say which claims no longer hold.
- The frozen draft in `BACFR/paper` reflects an even older framing.
- The **wins page** (Artifact `https://claude.ai/artifact/5wEB44oe4zR9dYo9tDn8R9`, 2 Dec) still credits FCT with gains that plain flips also give. It needs correcting.

**Options:**
- **Recommended by the evidence: an FCT paper that answers "what makes flip-consistency training work?"**
  - FCT stays the subject.
  - The findings are flips doing the work, the dissection, orientation fragility, and the epoch-picking lesson.
  - Precedent: *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation* (Isensee et al., MICCAI 2024, arXiv 2404.09556). That precedent rests on breadth, so a third network (vanilla vs plain flips) would strengthen this one.
- **Not supportable:** "FCT beats flip augmentation", or any FCT paper without plain flips as a baseline.
- **Possible but long:** a semi-supervised FCT, with consistency on unlabeled images, the one setting where consistency should add information. It overlaps heavily with TCSM, mean teacher and FixMatch, would need a novelty check, and takes two weeks or more.
- **Retired:**
  - more Polyp-PVT seeds, since its PolypGen edge over flips is only +0.11 pp;
  - the cross-view sharpness step;
  - a feature-level pull;
  - weight averaging as a source of gain;
  - 90° rotations.

Four councils were run along the way; their transcripts are in Claude's scratchpad, not in the repo. Council 3 advised a pre-registered dissection ("Views, not consistency"). Council 4 advised no add-on, and a fix for the missing flip baseline and test-set picking. The experiments since then followed that advice.

---

## 8. Open items

1. **Decide the framing** with the supervisor. Everything else waits on it.
2. **Optional:** a third network, vanilla vs plain flips. Six plain-flip runs take about 6–15 GPU-hours depending on the network, plus vanilla runs where none exist. The freeze is mid-December.
3. **HGM:** check its status on the server.
4. **Update `research/artifacts/FCT_tracker.xlsx`.** It has not been updated since 2 Dec: add the runs, results and decisions from 3–5 Dec.
5. **Correct the wins page** once the framing is decided.
6. **Draft the outline and abstract** for the chosen framing (offered, not started).
7. Before submission, check the literature again: which official polyp recipes flip, and whether anyone has reported flip augmentation's effect or the orientation fragility of polyp networks.

---

## 9. Server cheat sheet

```bash
cd ~/projects/Polyp-PVT && git fetch origin claude/sleepy-planck-2zQ5C
git show origin/claude/sleepy-planck-2zQ5C:<file> > <file>   # one file at a time; never while it is running
python test_flip_control.py | tail -1    # TEST_FLIP_CONTROL PASSED
python test_fct_step.py | tail -1        # ALL MATCH
bash check_progress.sh ARM1 ARM2          # status of each seed's run
DRY_RUN=1 bash <launcher>.sh 1            # print the commands only
GPU=0 nohup bash <launcher>.sh 1 2 3 > x_gpu0.out 2>&1 &
GPU=1 nohup bash <launcher>.sh 4 5 6 > x_gpu1.out 2>&1 &
bash <launcher>.sh summary 2>&1 | tee <name>_summary.txt   # only when all six runs have finished
git checkout -b <experiment> && git add logs_<ARM>_s*.txt <name>_summary.txt flip_gap.tsv *.out \
  && git commit -m "..." && git push -u origin <experiment>
```

**Pitfalls seen:**
- **Overwriting a running launcher.** Bash reads scripts while running them. On 4 Dec this stopped a queue after its first run, and the run's scoring had to be done by hand.
- **`PRANETV2_ROOT` unset on the server.** The launchers default to `../PraNet-V2/binary_seg`; standalone scripts need `--host_root ${PRANETV2_ROOT:-../PraNet-V2/binary_seg}`.
- **Running the summary early.** If a seed is missing, the summary skips it or falls back to older runs.

---

## 10. File index (experiments repo)

**`Train_noaug.py` options added in December:**
- `--flip_control 1`: random flips with each image's mask, from their own random generator.
- `--flip_passes N`: passes of different images per step. 3 = FCT's compute, 1 = stock.
- `--orientations 3|8`.
- `--save_indomain 1`.
- Existing options used: `--ema`, `--eval_every`.

**Launchers:**

| Launcher | Arms |
|---|---|
| `run_1288.sh` | Main Polyp-PVT arms |
| `run_pranetv2_views.sh` | PraNet-V2 views alone |
| `run_pranetv2_flipcontrol.sh` | `FLIP3`, and fresh views alone (`ARM=views`) |
| `run_pranetv2_orient.sh` | `FLIP1` / `ROT8` |
| `run_pvt_flips.sh` | `PVT_FLIP1` |
| `run_polypgen.sh` | PolypGen scoring |
| `run_fct_vs_flips_polypgen.sh` | FCT vs plain flips on PolypGen |

**Analysis:**

| Script | Purpose |
|---|---|
| `seed_summary.py` | Official paired statistics |
| `indomain_pick.py` | Epoch-picking rules; `--compare`, `--ema` |
| `flip_gap.py` | Flip gap |
| `feature_flip_gap.py` | Feature-level checks |
| `grad_cos_check.py` | Gradient similarity |
| `check_progress.sh` | Run status |

**Tests:** `test_flip_control.py`, `test_fct_step.py` (CPU).

**Records:** `results/*.md` (one per experiment, each with its rule and checks), `research/history/STORY.md`, `research/artifacts/FCT_tracker.xlsx`.
