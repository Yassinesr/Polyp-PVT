"""ELOC (Error-Level Orientation Consistency) training for PraNet-V2.

MaxUp-based orientation-robust supervised training for polyp segmentation.
Minimizes the maximum per-image supervised segmentation loss across D4 orientations.

Key principle:
L_ELOC = (1/B) × sum_i max_T e(i,T)

Where:
- e(i,T) = supervised loss for image i under transformation T
- Maximum is per-image BEFORE batch averaging (not max of batch means)
- For K orientations: max(e) = mean(e) + [max(e) - mean(e)]

ELOC promotes consistently low supervised errors across orientations without
forcing predictions to agree (no explicit consistency loss).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from lib.d4_transforms import apply_d4, inverse_d4, sample_d4_candidates


def compute_per_image_loss(model, images, masks, host, candidates):
    """Compute per-image supervised loss for each candidate orientation.

    Args:
        model: Segmentation model
        images: (B, C, H, W) batch
        masks: (B, 1, H, W) or (B, H, W) ground truth
        host: Host object with loss function
        candidates: List of D4 transform IDs per image, shape (B, n_candidates)

    Returns:
        losses: (B, n_candidates) per-image losses
    """
    B = images.shape[0]
    n_cand = len(candidates[0])
    device = images.device

    losses = torch.zeros(B, n_cand, device=device)

    # Compute loss for each candidate orientation of each image
    for img_idx in range(B):
        for cand_idx, transform_id in enumerate(candidates[img_idx]):
            # Transform single image-mask pair
            img_t, mask_t = apply_d4(
                images[img_idx:img_idx+1],
                masks[img_idx:img_idx+1],
                transform_id
            )

            # Forward pass
            with torch.cuda.amp.autocast(enabled=True):
                outputs = model(img_t)

                # Host-specific loss (structure_loss_fgbg for PraNet-V2)
                if hasattr(host, 'loss_per_image'):
                    loss = host.loss_per_image(outputs, mask_t)
                else:
                    # Fallback: compute host loss and assume it's already per-image
                    loss = host.loss(outputs, mask_t)
                    if loss.dim() == 0:  # Scalar - need per-image version
                        raise NotImplementedError(
                            "Host loss returns scalar. Implement per-image version."
                        )

            losses[img_idx, cand_idx] = loss.item() if loss.dim() == 0 else loss.mean()

    return losses


def eloc_step_graph_based(model, images, masks, host, candidates, optimizer, scaler):
    """ELOC training step using exact graph-based MaxUp (Option A).

    Computes all candidates with gradients enabled, selects max per image,
    averages and backpropagates.

    Memory: Keeps all candidate graphs in memory simultaneously.
    Accuracy: Exact per-image maximum.
    """
    B = images.shape[0]
    n_cand = len(candidates[0])
    device = images.device

    # Store per-image candidate losses (with gradients)
    all_losses = []

    for img_idx in range(B):
        img_losses = []
        for cand_idx, transform_id in enumerate(candidates[img_idx]):
            img_t, mask_t = apply_d4(
                images[img_idx:img_idx+1],
                masks[img_idx:img_idx+1],
                transform_id
            )

            with torch.cuda.amp.autocast(enabled=True):
                outputs = model(img_t)
                # Compute per-image loss (preserve gradients)
                loss = host.loss(outputs, mask_t)
                img_losses.append(loss)

        all_losses.append(torch.stack(img_losses))

    # Stack: (B, n_cand)
    loss_matrix = torch.stack(all_losses)

    # Per-image maximum
    max_losses, _ = loss_matrix.max(dim=1)  # (B,)

    # Batch mean
    eloc_loss = max_losses.mean()

    # Backward
    optimizer.zero_grad()
    scaler.scale(eloc_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return eloc_loss.item(), max_losses.detach()


def eloc_step_recompute(model, images, masks, host, candidates, optimizer, scaler):
    """ELOC training step using no-gradient scoring + selected recompute (Option B).

    Scores candidates without gradients, selects worst per image,
    recomputes selected batch with gradients.

    Memory: Lower activation memory (one graph at a time during scoring).
    Accuracy: Approximate if BatchNorm stats change between scoring and training.
    """
    B = images.shape[0]
    n_cand = len(candidates[0])
    device = images.device

    # Phase 1: Score all candidates without gradients
    model.eval()  # Freeze BatchNorm for consistent scoring

    candidate_losses = torch.zeros(B, n_cand, device=device)

    with torch.no_grad():
        for img_idx in range(B):
            for cand_idx, transform_id in enumerate(candidates[img_idx]):
                img_t, mask_t = apply_d4(
                    images[img_idx:img_idx+1],
                    masks[img_idx:img_idx+1],
                    transform_id
                )

                with torch.cuda.amp.autocast(enabled=True):
                    outputs = model(img_t)
                    loss = host.loss(outputs, mask_t)
                    candidate_losses[img_idx, cand_idx] = loss.item()

    # Select worst candidate per image
    selected_indices = candidate_losses.argmax(dim=1)  # (B,)

    # Phase 2: Recompute selected candidates with gradients
    model.train()

    selected_images = []
    selected_masks = []

    for img_idx in range(B):
        transform_id = candidates[img_idx][selected_indices[img_idx]]
        img_t, mask_t = apply_d4(
            images[img_idx:img_idx+1],
            masks[img_idx:img_idx+1],
            transform_id
        )
        selected_images.append(img_t)
        selected_masks.append(mask_t)

    selected_batch = torch.cat(selected_images, dim=0)
    selected_batch_masks = torch.cat(selected_masks, dim=0)

    # Forward with gradients on selected batch
    with torch.cuda.amp.autocast(enabled=True):
        outputs = model(selected_batch)
        eloc_loss = host.loss(outputs, selected_batch_masks)

    # Backward
    optimizer.zero_grad()
    scaler.scale(eloc_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return eloc_loss.item(), candidate_losses.max(dim=1)[0]


def mean_supervision_step(model, images, masks, host, candidates, optimizer, scaler):
    """Multi-view mean supervision (A3 control).

    L_mean = (1/B) × sum_i mean_T e(i,T)

    Average across candidate orientations per image, then batch average.
    """
    B = images.shape[0]
    n_cand = len(candidates[0])

    total_loss = 0.0

    for img_idx in range(B):
        img_losses = []
        for transform_id in candidates[img_idx]:
            img_t, mask_t = apply_d4(
                images[img_idx:img_idx+1],
                masks[img_idx:img_idx+1],
                transform_id
            )

            with torch.cuda.amp.autocast(enabled=True):
                outputs = model(img_t)
                loss = host.loss(outputs, mask_t)
                img_losses.append(loss)

        # Mean over candidates for this image
        total_loss += torch.stack(img_losses).mean()

    # Mean over batch
    mean_loss = total_loss / B

    optimizer.zero_grad()
    scaler.scale(mean_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return mean_loss.item()


if __name__ == '__main__':
    print("ELOC MaxUp implementation")
    print("- eloc_step_graph_based: Exact per-image max, higher memory")
    print("- eloc_step_recompute: Lower memory, approximate if BN changes")
    print("- mean_supervision_step: A3 control (mean aggregation)")
