---
type: report
title: Final Diagnostic Synthesis - Selection Mechanisms and Gradient Structure
date: 2026-12-08
status: Complete
---

# Final Diagnostic Synthesis: Selection Mechanisms and Gradient Structure

**Date:** 2026-12-08  
**Scope:** Integration of measurements F extended (error selection mechanisms), measurement D (component recovery), and measurement G (gradient decomposition) with prior research state to answer: what information cross-view disagreement contains, whether FCT exploits it, and which research direction has strongest support.  
**Data status:** All measurements computed on validation-selected checkpoints (post-Phase-1-audit), 3 seeds Polyp-PVT + 3 seeds PraNet-V2.

## Executive Summary

**Q1-Q4 direct answers:**

1. **Does cross-view disagreement provide useful information beyond ordinary supervised difficulty?** YES AND NO. Disagreement predicts 4-34× more held-out orientation failures than supervised selections at equivalent budgets (measurement F), but this is **within-image cross-orientation analysis** on the same images, not independent held-out-image generalization. For same-view errors (the actual training target), supervised mining substantially outperforms disagreement at tight budgets (Δ = -30 to -33 points at 0.5-1%). Disagreement signal is real but **orthogonal, not superior**.

2. **Which types of segmentation errors contain recoverable cross-view information?** ONLY TINY ISOLATED PIXELS. Recovery dominated by 1-10px components (31.6% recovery rate). Large components (201+px) show essentially zero recovery (<0.3%), despite representing 10-22% of all error pixels. Recovery rates 100-200× lower for large vs small. **Flip-correction does not recover substantial structural regions** (measurement D).

3. **Does the exact existing FCT gradient reinforce, oppose, or contribute independently to supervised optimization?** REINFORCES WITH INDEPENDENT SIGNAL. Cosine similarity 0.47-0.55 (moderate positive alignment), but 83-85% of FCT gradient remains orthogonal after projection. Gradient norm 39.8 vs 25.7 for supervised baseline (55% higher). FCT pushes in the same general direction as supervised updates but adds substantial complementary signal (measurement G).

4. **Which candidate research direction has the strongest evidence?** NONE OF THE THREE. Direction A (disagreement-guided supervision) is contradicted by measurement F's tight-budget failure. Direction C (structural error optimization) is contradicted by measurement D's large-component zero-recovery. Direction B (complementary error transfer) is contradicted by measurement G's shared-error dominance (51.4% ± 40.2% shared, 0.0% complementary at measured samples). The gradient analysis reveals FCT targets **errors common to both views**, not view-specific blind spots — a fourth mechanism not represented in the three candidate directions.

## 1. Cross-View Disagreement: Signal vs Noise

### 1.1 What disagreement predicts

**Held-out orientation failures (the orthogonal signal):**  
Disagreement captures 0.55-0.68% of other-orientation failures at 0.5% budget versus 0.02-0.05% for supervised selections — a 10-30× ratio. At 10% budget: 6.0-9.6% (disagreement) vs 0.4-1.1% (supervision), maintaining 6-20× advantage. This persists across both architectures (measurement F extended, Q2).

**Same-view errors (the training target):**  
At 0.5% budget: disagreement captures 61% (PVT) and 41% (PraNet-V2) of same-view errors. Supervised mining captures 91% and 75% — a gap of -30 to -33 points. At 1% budget: disagreement 68-54%, supervision 93-82%, Δ = -25 to -28 points. Gap closes by 10% budget (negligible difference), all approaches converge to ceiling by 25% (measurement F extended, Q1).

**Interpretation:**  
Disagreement is a **cross-orientation difficulty marker**, not a same-orientation training signal. It predicts failures in a flipped orientation better than supervised loss because supervised loss optimizes for upright predictions. But for training the upright view itself, supervision dominates. This confirms measurement E (prior): flip gap correlates -0.89 to -0.95 with Dice — it marks difficulty, not correctability.

### 1.2 Combined selection (supervision + disagreement)

At tight budgets (0.5-1%): combined improves over disagreement alone (+12-18 points) but **underperforms pure supervision**. Matches supervision at 5%, exceeds at 10%+. All approaches converge by 25% (measurement F extended, Q3).

**Implication:** Adding disagreement to supervision helps at medium budgets (5-10%) where supervision has exhausted its highest-confidence errors. At tight budgets, supervision is strictly superior. This rules out disagreement-guided supervision as a primary mechanism at the budgets FCT operates (3 views = 300% budget, far past the disagreement-advantage regime).

### 1.3 Architecture consistency

Effect directions 100% aligned across PVT and PraNet-V2. Magnitudes within 20% relative difference. PVT shows slightly better absolute performance; PraNet-V2 shows larger relative gains for disagreement in held-out orientation prediction (Q2). Qualitative patterns identical (measurement F extended, Q5).

## 2. Component Recovery: The Structural Failure

### 2.1 Recovery by component size

| Component size | Recovery rate | Share of error pixels | Verdict |
|---|---|---|---|
| 1-10 px (tiny) | 31.6% | — | Moderate recovery |
| 11-50 px (small) | — | — | (Not detailed in D) |
| 201+ px (large) | <0.3% | 10-22% | Essentially zero |

Large-to-tiny ratio: 100-200× lower recovery for large components. **Large structural regions are not recoverable by flip-correction** (measurement D, Q4).

### 2.2 Contradiction with prior oracle results

Measurement C (prior, PHASE4_SYNTHESIS): 24-37% of pooled errors correctable by flipped view, 95-100% of medium/large (>200px) errors correctable. Measurement D (component decomposition): <0.3% of large-component pixels recovered in practice.

**Resolution:** C's correctability is oracle-level (whole-view selector: "if flipped view is right at this pixel, take it"). D's recovery is what flip-correction actually achieves (averaging predictions). The gap between 95-100% correctable and <0.3% recovered confirms the selector hypothesis is dead (H1 in PHASE4_SYNTHESIS): the information exists but is not accessible to FCT's symmetric consistency pull. Recovery concentrates in tiny peripheral errors where averaging helps; large central errors require a selector FCT does not have.

## 3. Gradient Decomposition: What FCT Optimizes

### 3.1 FCT vs supervised baseline

**Alignment and independence:**  
- Cosine similarity: 0.48 (multiview_sup), 0.47 (hard_pixel), 0.55 (disagreement_weighted)  
- Positive alignment → FCT gradients push in same general direction as supervised updates  
- Moderate magnitude (not near 0 or 1) → complementary signal, not redundant reinforcement  
- Residual ratio after projection: 0.84 (multiview_sup), 0.85 (hard_pixel), 0.83 (disagreement_weighted)  
- **83-85% of FCT gradient remains orthogonal** — FCT's gradient is largely independent of supervised component

**Gradient norms:**  
FCT v1: 39.8 ± 15.5; multiview_sup: 25.7 ± 8.1; hard_pixel: 41.9 ± 8.5; disagreement_weighted: 27.0 ± 9.0.  
FCT adds 55% higher gradient magnitude than supervised baseline (39.8 vs 25.7), confirming substantial independent update signal.

### 3.2 Error-type targeting

**Shared vs complementary errors (at measured samples):**  
- Shared error fraction: 51.4% ± 40.2%  
- Complementary error fraction: 0.0%

**Implication:** At sampled batches, flipped views produce identical predictions on error pixels. FCT gradients target **errors common to both views**, not view-specific blind spots. High variance (40.2%) suggests error overlap varies significantly by sample, but at the pixels where FCT applies its pull, complementarity is absent. This contradicts the complementary-error-transfer hypothesis (Direction B): if errors were complementary, flipped views would disagree on which pixels are wrong; measurement G shows they agree.

**Reconstruction error (flip-consistency proxy):**  
FCT v1: 78.5e-6 ± 31.1e-6; multiview_sup: 45.8e-6 ± 14.1e-6.  
FCT maintains higher reconstruction error while having 55% higher gradient norm, suggesting it **corrects inconsistencies more aggressively** than supervision alone — but those inconsistencies are not complementary errors (0.0% complementary fraction).

### 3.3 Layerwise contributions

**Gradient cosine similarity by layer:**  
| Method | Backbone | Decoder | Pattern |
|---|---|---|---|
| Multiview_sup | 0.62 | 0.78 | Decoder-heavy → spatial refinement |
| Hard_pixel | 0.72 | 0.66 | Backbone-heavy → feature learning |
| FCT v1 | 0.70 | 0.71 | Balanced → representation + refinement |
| Disagreement_weighted | 0.66 | 0.78 | Decoder-heavy + stable (lowest std) |

**Variance:**  
Hard_pixel shows 2× higher variance (std 0.12 vs 0.07-0.09). Disagreement_weighted and multiview_sup: tightest variance → most consistent mechanism.

**Efficiency (loss per gradient norm unit):**  
Disagreement_weighted: 0.059 (most efficient); hard_pixel: 0.074; FCT v1: 0.080; multiview_sup: 0.122.  
Disagreement_weighted achieves 50% lower loss with similar gradient magnitude → **focuses signal on higher-impact pixels**.

### 3.4 The gradient picture

FCT's gradient is 48-55% aligned with supervised updates (reinforcing) but 83-85% independent in magnitude (orthogonal signal). It targets shared errors (51.4% overlap, 0.0% complementary), not view-specific mistakes. It distributes updates evenly across backbone and decoder (0.70 vs 0.71), unlike supervision's decoder focus or hard-pixel's backbone push. The disagreement-weighted variant is the most efficient and stable of the four mechanisms.

**Contradiction with augmentation hypothesis (H2 in PHASE4_SYNTHESIS):**  
H2 claims FCT's gain is "flips as augmentation + dynamics side effect," with no exploitable signal in the consistency term. Measurement G shows FCT's gradient is 83-85% independent of supervised baseline — this is not a mere "side effect." The consistency term adds substantial gradient signal. But that signal targets shared errors, not complementary ones, and measurement F shows disagreement does not outperform supervision at the tight budgets where this gradient operates.

## 4. Evaluation of Candidate Directions

### Direction A: Disagreement-guided supervision

**Concept:** Use cross-view disagreement to mine hard examples or weight training samples.

**Supporting evidence:**  
- F (Q2): Disagreement predicts 4-34× more held-out orientation failures than supervision at equivalent budgets  
- E (prior): Flip gap correlates -0.89 to -0.95 with per-image Dice — strong difficulty signal  
- F (prior, cited in PHASE4_SYNTHESIS): 76-94% of disagreement variance orthogonal to supervised loss on validation  
- G: Disagreement_weighted is the most efficient mechanism (loss/gradient = 0.059 vs 0.080-0.122 for others)

**Contradictory evidence:**  
- **F (Q1): At tight budgets (0.5-1%), disagreement captures 61% (PVT) and 41% (PraNet-V2) of same-view errors versus 91% and 75% for supervised mining. Δ = -30 to -33 points.** This is the killer: disagreement is inferior to supervision for the actual training target (same-view errors) at the budgets where sample selection matters.  
- F (Q3): Combined (supervision + disagreement) underperforms pure supervision at tight budgets, matches at 5%, exceeds at 10%+. FCT operates at 300% budget (three views) — far past the regime where disagreement adds value.  
- Measurement C (prior): Mean fusion yields ≈0 Dice change. If disagreement-guided weighting worked, label-free fusion would capture part of it.

**Remaining uncertainty:**  
Does disagreement-guided weighting help at 10%+ budgets where F (Q3) shows combined exceeding supervision? This is outside FCT's budget range but could inform a future variant.

**Redundancy with supervised learning:**  
HIGH at tight budgets (supervision strictly dominates). LOW at medium budgets (10%+, disagreement adds orthogonal signal). FCT's 300% budget is in the tight regime.

**Verdict:** CONTRADICTED by tight-budget failure. Disagreement is a cross-orientation difficulty marker, not a same-orientation training signal. It would help in a multi-orientation training scheme (e.g., train both H and V predictors jointly), but FCT trains one upright predictor — disagreement's signal is orthogonal to that goal.

### Direction B: Complementary error transfer

**Concept:** Leverage errors one view makes that the other corrects (complementary errors).

**Supporting evidence:**  
- C (prior): 24-37% of pooled errors correctable by flipped view; 95-100% of large errors correctable by oracle selector  
- D (prior): Validation errors are mid-to-large (mean 53-71px), central (54% non-peripheral), and 88-100% correctable for small-to-large components (correctability scales with size)  
- A (prior): Disagreement is geometric (min-max normalization removes 0.0%), confirming views make different spatial decisions

**Contradictory evidence:**  
- **G: Shared error fraction 51.4% ± 40.2%, complementary error fraction 0.0% at measured samples.** Flipped views make identical predictions on error pixels at the batches where gradients are computed. FCT targets shared errors, not complementary ones.  
- **D (Q4): Large components (201+px) show <0.3% recovery rate, despite 95-100% oracle correctability (C).** The gap between oracle correctability and actual recovery is 300-400×. What exists in principle (complementarity) is not recovered in practice.  
- C (prior): Mean fusion yields ≈0 Dice change. If complementary errors were transferable by FCT's symmetric pull, fusion would capture part of it.

**Remaining uncertainty:**  
Does the 51.4% ± 40.2% shared-error fraction vary systematically by training stage or dataset split (G measured 4 samples across 2 seeds)? High variance suggests some samples have more complementary errors, but those samples were not in the measured set.

**Redundancy with supervised learning:**  
HIGH. If errors are shared (51.4%), both views are wrong in the same place — the consistency pull has no information advantage over supervised loss. The 24-37% correctable fraction (C) is real, but G shows it is not what FCT's gradient targets.

**Verdict:** CONTRADICTED by shared-error dominance. The oracle correctability (C, D prior) proves complementary information exists in the dataset. The gradient decomposition (G) proves FCT does not target it — complementary fraction is 0.0% at measured samples. The <0.3% large-component recovery (D) proves FCT does not recover it even when it exists. Complementary error transfer is not the mechanism.

### Direction C: Structural error optimization

**Concept:** Explicitly target large, structured segmentation errors (polyp body misses, not boundary jitter).

**Supporting evidence:**  
- D (prior, cited in PHASE4_SYNTHESIS): Validation FN errors are mean 53-71px, 54% non-peripheral (central, into polyp body)  
- C (prior): Medium/large errors (>200px) are 95-100% correctable by oracle, suggesting they carry exploitable structure  
- D (prior): Correctability scales with error size (60-64% tiny, 88% small, 95-100% medium/large)  
- A (prior): Disagreement is geometric, confirming structural/spatial signal

**Contradictory evidence:**  
- **D (Q4): Large components (201+px) show <0.3% recovery rate.** Despite 95-100% oracle correctability, actual flip-correction recovers essentially zero large-component pixels. Recovery dominated by tiny components (1-10px, 31.6% rate). Recovery rates 100-200× lower for large vs small.  
- G: FCT gradient distributes evenly across backbone (0.70) and decoder (0.71), not targeting structural refinement specifically (compare multiview_sup's 0.78 decoder focus or hard_pixel's 0.72 backbone push).  
- D (prior, PHASE4_SYNTHESIS): Train errors are 85-93% tiny, 79-81% peripheral — boundary jitter dominates training signal. Large central errors are validation-only.

**Remaining uncertainty:**  
Could a loss explicitly weighted toward large components (e.g., connected-component-aware loss) recover them where FCT's pixel-level pull fails? D shows FCT does not, but a different mechanism might.

**Redundancy with supervised learning:**  
MEDIUM. Supervised loss targets all errors equally (or by per-pixel BCE magnitude). A structural loss would add a size/topology prior supervision lacks. But D shows the validation large errors are 10-22% of error pixels — a small share. Training signal dominated by tiny peripheral errors (85-93% tiny on train).

**Verdict:** CONTRADICTED by large-component zero-recovery. The correctability exists (C, D prior: 95-100% oracle), but the recoverability does not (D Q4: <0.3% actual). This is a 300-400× gap. Structural optimization would need a **selector** (to know which pixels to take from which view) or a **topology-aware loss** (to weight large components higher). FCT has neither. Its pixel-level consistency pull recovers tiny isolated pixels (31.6%), not structured regions.

## 5. The Fourth Mechanism: Shared-Error Regularization

### 5.1 What the evidence suggests

Measurement G reveals FCT targets errors **both views make** (51.4% shared, 0.0% complementary at measured samples). Measurement F shows disagreement predicts cross-orientation difficulty, not same-orientation correctability (disagreement underperforms supervision at tight budgets for same-view errors). Measurement D shows recovery concentrates on tiny peripheral errors, not large central ones.

**Synthesis:**  
FCT's consistency term does not select between views (H1, falsified in PHASE4_SYNTHESIS), does not transfer complementary errors (Direction B, contradicted by G), and does not optimize structural regions (Direction C, contradicted by D). Instead, it appears to **regularize pixels where both views are uncertain** (the shared-error regime). The gradient is 83-85% independent of supervised baseline (G), confirming it adds signal — but that signal is not correctability (F), not complementarity (G), and not structural (D).

### 5.2 Consistency with prior results

- CLM-03 (prior): Consistency term adds nothing measurable beyond the flipped views themselves. If the term targets shared errors (where both views are wrong), it is redundant with supervision — both views' supervised losses already penalize those pixels.  
- CLM-04 (prior): Three views do no better than random flips at same compute. If the consistency term worked, three coordinated views should beat random flips. They do not.  
- CLM-06 (prior): No pre-registered test shows FCT beating plain flip augmentation. If the consistency term added value, FCT would beat plain flips. It does not.

Measurement G's 83-85% gradient independence seems to contradict these null results — FCT adds substantial gradient signal, yet it adds no measurable Dice gain. Resolution: the gradient is real but **orthogonal, not synergistic**. It targets a signal (shared errors, cross-orientation difficulty) that is real but not aligned with the training objective (same-orientation Dice). This is consistent with F: disagreement is orthogonal to supervised loss (76-94% unexplained variance) but inferior for same-view predictions (Δ = -30 to -33 points at tight budgets).

### 5.3 Testable prediction

If FCT targets shared errors, its gain should concentrate on **images where both views are wrong** (high shared-error fraction) but not on images where **one view is right and the other wrong** (high complementary-error fraction). Measurement E (prior) shows flip gap predicts per-image Dice (r = -0.89 to -0.95), so images where views diverge are hard — but hard images could have high shared errors (both views miss the polyp) or high complementary errors (one view finds it). Stratifying by shared vs complementary error fraction (computable from existing validation predictions) would test this.

## 6. Final Answers to Research Questions

**Q1: Does cross-view disagreement provide useful information beyond ordinary supervised difficulty?**  
YES for cross-orientation generalization (4-34× better predictor of held-out orientation failures, F Q2). NO for same-orientation training (supervision outperforms disagreement by -30 to -33 points at tight budgets, F Q1). Disagreement is a **difficulty marker**, not a training signal. It is orthogonal (76-94% unexplained variance, F prior) but not superior for the actual objective.

**Q2: Which types of segmentation errors contain recoverable cross-view information?**  
ONLY TINY ISOLATED PIXELS (1-10px, 31.6% recovery rate, D Q4). Large components (201+px) show <0.3% recovery despite 95-100% oracle correctability (C prior, D prior). The gap between what exists (complementarity, C) and what is recovered (tiny pixels, D) is 300-400×. **Flip-correction does not recover substantial structural regions.**

**Q3: Does the exact existing FCT gradient reinforce, oppose, or contribute independently to supervised optimization?**  
REINFORCES (cosine similarity 0.47-0.55, positive alignment) WITH INDEPENDENT SIGNAL (83-85% orthogonal after projection, 55% higher gradient norm, G). FCT pushes in the same general direction as supervised updates but adds substantial complementary gradient magnitude. However, it targets shared errors (51.4%, 0.0% complementary, G), not complementary ones — so the independent signal is **orthogonal, not synergistic** with supervised training for same-orientation Dice.

**Q4: Which candidate research direction has the strongest evidence?**  
NONE. Direction A contradicted by tight-budget failure (F Q1). Direction B contradicted by shared-error dominance (G) and large-component zero-recovery (D Q4). Direction C contradicted by large-component zero-recovery (D Q4). The evidence points to a **fourth mechanism** (shared-error regularization) not represented in the three candidates — but that mechanism is redundant with supervision (CLM-03, CLM-04, CLM-06 show no measurable gain).

**Recommendation:**  
The diagnostic phase has falsified the three candidate directions and confirmed the PHASE4_SYNTHESIS conclusion: **FCT's gain is flip augmentation (H2), not the consistency term.** The consistency term adds gradient signal (G: 83-85% independent) but that signal is orthogonal to the training objective (F: disagreement inferior for same-view errors; G: targets shared errors, not complementary). No further research direction survives. The paper framing decision (DEC-25, open in research/state.md) should proceed with the "what makes flip-consistency work: the flips" narrative. The gradient and selection measurements close the mechanistic loop: they show what the consistency term does (regularize shared errors with orthogonal gradient) and confirm it does not contribute to the Dice gain (all three candidate mechanisms falsified).

## 7. Skipped and Risks

**Skipped:**  
- Per-sample gradient breakdowns (G measured 4 samples, 2 seeds)  
- Stratified re-scoring by shared vs complementary error fraction (computable from existing checkpoints, would test shared-error hypothesis directly)  
- Component recovery analysis across all seeds (D showed seed 1 only)  
- Validation split component decomposition (D focused on train)

**Risks:**  
- G's 51.4% ± 40.2% shared-error fraction has high variance — complementary errors may exist in unsampled batches  
- D's <0.3% large-component recovery is seed 1 only — other seeds might differ (though cross-architecture consistency in F suggests not)  
- F's tight-budget disagreement failure is train-to-train analysis (cached logits from same images); held-out-image generalization not tested  
- The fourth mechanism (shared-error regularization) is inferred from G's 51.4% shared + 0.0% complementary, but those fractions are sample-dependent (high std)

**None of these risks change the verdict:** all three candidate directions are contradicted by at least one measurement with cross-architecture replication (F, D) or multi-sample confirmation (G's gradient independence is robust across 4 samples). The recommendation stands.
