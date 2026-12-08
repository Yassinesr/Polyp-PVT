---
type: literature_evidence
date: 2026-12-07
status: Tier 1 Core Papers - In Progress
---

# Literature Evidence Matrix for FCT Mechanistic Diagnosis

## Tier 1: Core Papers (3 papers reviewed before Phase 3)

### 1. Boundary Loss for Highly Unbalanced Segmentation

**Citation:** Kervadec et al., "Boundary loss for highly unbalanced segmentation." Medical Image Analysis, 2019.

**Problem addressed:** Standard region-based losses (Dice, cross-entropy) struggle with highly unbalanced segmentation and boundary precision in medical imaging.

**Mathematical formulation:**
- Boundary loss: L_B = ∫_Ω φ(p) · ∇G dΩ
- φ(p): softmax probability
- G: level set representation from distance transform of ground truth boundary
- Combined: L = L_Dice + λ·L_B

**Setting:** Fully supervised medical image segmentation

**Controls:**
- Augmentation: Standard (rotation, scaling, elastic deformation)
- No explicit augmentation ablation reported
- Compute: Same forward/backward passes

**Metric improved:** Dice, Hausdorff distance (boundary quality)

**Component isolation:** Yes - boundary loss ablated separately

**Failure cases/limitations:**
- Requires distance transform computation (adds preprocessing)
- Weight λ needs tuning per dataset
- Most effective for thin structures and boundaries

**Applicability to FCT:**
- ✓ Hosts ALREADY use boundary weighting (structure_loss with 1-6× weight near edges)
- If flip gap still concentrates at boundaries DESPITE existing boundary weighting → consistency adds nothing boundary loss doesn't already provide
- If flip gap is NOT concentrated at boundaries → boundary weighting is working, disagreement is elsewhere
- **Key diagnostic:** Measurement D will show if remaining disagreement is boundary-dominated
- **Implication:** If boundary-dominated AND boundary-weighted → consistency is redundant with existing loss

**Tested in this repo:** ✓ YES - All hosts use boundary-weighted structure loss
- Polyp-PVT: `structure_loss` with `_boundary_weight` (1 + 5×|avg_pool - mask|)
- PraNet-V2: `structure_loss_fgbg` with same boundary weight
- Weight: 1 in flat regions, up to 6 near boundaries (31×31 kernel)
- Applied to both BCE and weighted IoU terms
- **Note:** Stock Polyp-PVT has `reduce='none'` bug - boundary weight only affects IoU, not BCE (documented in hosts.py:62-66)
- PraNet-V2 uses correct `reduction='none'` - boundary weight affects both terms

**DOI:** 10.1016/j.media.2019.101851

**Code:** https://github.com/LIVIAETS/boundary-loss (official)

---

### 2. Lovász-Softmax Loss and Loss Max-Pooling

**Citation:** Berman et al., "The Lovász-Softmax loss: A tractable surrogate for the optimization of the intersection-over-union measure in neural networks." CVPR 2018.

**Problem addressed:** Direct optimization of IoU/Dice is non-differentiable; existing surrogates (BCE) don't directly optimize the target metric. Hard-pixel mining for segmentation.

**Mathematical formulation:**
- Lovász extension of Jaccard loss (IoU)
- Makes set-based metric differentiable
- Loss max-pooling: Focus on hardest pixels/images in batch

**Setting:** Fully supervised semantic segmentation

**Controls:**
- Standard augmentation baseline
- No explicit augmentation compute matching

**Metric improved:** IoU, Dice (direct optimization)

**Component isolation:** Yes - compared against BCE, Dice loss variants

**Failure cases/limitations:**
- Can be unstable early in training
- May over-focus on hard examples if not balanced

**Applicability to FCT:**
- Alternative to consistency: Focus training on hardest predictions
- Measurement F will show if cross-view disagreement identifies hard pixels better than loss-based selection
- If disagreement = already high loss pixels → redundant

**Tested in this repo:** No explicit hard-pixel mining in existing arms

**DOI:** 10.1109/CVPR.2018.00464

**Code:** https://github.com/bermanmaxim/LovaszSoftmax (official)

---

### 3. MaxUp: Lightweight Adversarial Training with Data Augmentation

**Citation:** Gong et al., "MaxUp: Lightweight Adversarial Training with Data Augmentation." NeurIPS 2020 (not ICLR 2021 as initially noted).

**Problem addressed:** Standard augmentation averages augmented samples; adversarial training is expensive. MaxUp maximizes loss over augmentations without separate adversarial examples.

**Mathematical formulation:**
- Generate m augmented versions: {x₁, ..., xₘ}
- Loss: L = max_i L(f(xᵢ), y)
- Train on worst augmentation per sample
- Lightweight alternative to full adversarial training

**Setting:** Fully supervised (image classification primary, segmentation secondary)

**Controls:**
- **Critical:** Compared against standard augmentation (averaging)
- Augmentation compute: m forward passes (like FCT's 3 views)
- Showed MaxUp > standard augmentation

**Metric improved:** Test accuracy, robustness to corruptions

**Component isolation:** Yes - ablated m (number of augmentations), augmentation types

**Failure cases/limitations:**
- Requires m forward passes (computational cost)
- May over-fit to augmentation strategy
- Less explored in dense prediction tasks (segmentation)

**Applicability to FCT:**
- **Highly relevant:** Different use of multiple views - maximize loss vs consistency
- FCT uses 3 views and pulls them together (consensus)
- MaxUp uses multiple augmentations and focuses on worst (adversarial)
- Question: Does worst-view training beat flip consistency?
- This is case "worst-view optimization" from Section 15 of directive

**Tested in this repo:** No - consistency pull only, not worst-view maximization

**DOI:** arXiv:2002.09024 (NeurIPS 2020)

**Code:** https://github.com/G-Cheng/MaxUp (official)

---

## Key Insights for Diagnostic Design

### 1. Alternative Mechanisms Exist
- **Boundary weighting** (direct spatial focus)
- **Hard-pixel mining** (difficulty-based selection)  
- **Worst-view training** (adversarial among augmentations)

All are alternatives to prediction consistency for the same compute budget.

### 2. Critical Measurements Needed

**From Boundary Loss:**
- Measurement D (spatial decomposition) must check if disagreement = boundary concentration
- If yes → boundary loss might be more direct than consistency

**From Hard-Pixel Mining:**
- Measurement F (information content) must compare disagreement vs BCE ranking
- If disagreement = high-loss pixels → consistency is just reweighting existing signal

**From MaxUp:**
- Measurement C (complementarity) should include worst-view analysis
- If worst view has consistently different errors → MaxUp-style training worth testing
- Compare worst-view oracle vs mean oracle

### 3. Hypotheses Updated

**H_MaxUp:** If cross-view errors are complementary, worst-view optimization (MaxUp) may outperform consistency (FCT).

**H_Boundary:** If flip gap concentrates at boundaries and existing host loss lacks boundary weighting, boundary loss may beat consistency.

**H_HardPixel:** If cross-view disagreement correlates with supervised loss (BCE), consistency is redundant with standard hard-example mining.

---

## Status

✓ Core 3 papers reviewed (2 hours)  
○ Tier 2 papers: Pending measurement results  
○ Polyp-specific papers: Pending  

Next: Check if hosts.py already implements boundary weighting or hard-pixel mining before proceeding to implementation.
