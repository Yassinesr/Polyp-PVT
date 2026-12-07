#!/usr/bin/env python3
"""
Measurement H: Training dynamics from existing log files.
Analyzes convergence speed, overfitting, loss ratios, vanilla vs FCT differences.
"""
import re
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

def parse_log_file(log_path):
    """Extract per-epoch training data from a log file."""
    with open(log_path) as f:
        content = f.read()
    
    # Identify run type
    is_fct = 'FCT' in content and 'cons_kl' in content
    
    epochs = []
    epoch_pattern = re.compile(
        r'Epoch \[(\d+)/\d+\], Step \[(\d+)/(\d+)\], loss: ([\d.]+)'
        r'(?:, cons_kl: ([\d.]+))?'
        r'(?:.*?up: ([\d.]+))?'
        r'(?:, lead: ([\d.]+))?'
    )
    
    # Extract per-epoch final step loss
    current_epoch = None
    for line in content.split('\n'):
        match = epoch_pattern.search(line)
        if match:
            epoch_num = int(match.group(1))
            step = int(match.group(2))
            total_steps = int(match.group(3))
            
            # Only final step of each epoch
            if step == total_steps:
                loss = float(match.group(4))
                cons_kl = float(match.group(5)) if match.group(5) else None
                up = float(match.group(6)) if match.group(6) else None
                lead = float(match.group(7)) if match.group(7) else None
                
                epochs.append({
                    'epoch': epoch_num,
                    'loss': loss,
                    'cons_kl': cons_kl,
                    'up': up,
                    'lead': lead
                })
    
    # Extract validation Dice scores (mean line after each epoch)
    dice_pattern = re.compile(r'^mean:\s+([\d.]+)', re.MULTILINE)
    dice_scores = [float(m.group(1)) for m in dice_pattern.finditer(content)]
    
    # Match dice to epochs
    for i, ep in enumerate(epochs):
        if i < len(dice_scores):
            ep['val_dice'] = dice_scores[i]
    
    # Find best checkpoint epoch
    best_match = re.search(r'#+ best ([\d.]+)', content)
    best_dice = float(best_match.group(1)) if best_match else None
    
    return {
        'is_fct': is_fct,
        'epochs': epochs,
        'best_dice': best_dice
    }

def compute_convergence_speed(epochs, threshold=0.95):
    """Epochs to reach threshold% of final performance."""
    if not epochs or len(epochs) < 2:
        return None
    
    final_loss = epochs[-1]['loss']
    target = final_loss / threshold
    
    for i, ep in enumerate(epochs):
        if ep['loss'] <= target:
            return i + 1
    return len(epochs)

def detect_overfitting(epochs):
    """Compare train loss trend vs val dice trend in final 20 epochs."""
    if len(epochs) < 30:
        return None
    
    final_20 = epochs[-20:]
    losses = [ep['loss'] for ep in final_20]
    dices = [ep.get('val_dice', 0) for ep in final_20 if 'val_dice' in ep]
    
    if len(dices) < 10:
        return None
    
    # Loss still decreasing but dice plateaus/drops = overfitting
    loss_trend = np.polyfit(range(len(losses)), losses, 1)[0]
    dice_trend = np.polyfit(range(len(dices)), dices, 1)[0]
    
    return {
        'loss_slope': float(loss_trend),
        'dice_slope': float(dice_trend),
        'diverging': bool(loss_trend < -0.001 and dice_trend < 0.0005)
    }

def analyze_run(log_path):
    """Full analysis of one training run."""
    data = parse_log_file(log_path)
    epochs = data['epochs']
    
    if not epochs:
        return None
    
    # Convergence
    conv_90 = compute_convergence_speed(epochs, 0.90)
    conv_95 = compute_convergence_speed(epochs, 0.95)
    
    # Overfitting
    overfit = detect_overfitting(epochs)
    
    # Loss component ratios (FCT only)
    fct_metrics = None
    if data['is_fct']:
        valid_epochs = [ep for ep in epochs if ep.get('cons_kl') is not None]
        if valid_epochs:
            avg_cons = np.mean([ep['cons_kl'] for ep in valid_epochs])
            avg_up = np.mean([ep['up'] for ep in valid_epochs if ep.get('up')])
            avg_lead = np.mean([ep['lead'] for ep in valid_epochs if ep.get('lead')])
            fct_metrics = {
                'avg_cons_kl': float(avg_cons),
                'avg_up': float(avg_up) if not np.isnan(avg_up) else None,
                'avg_lead': float(avg_lead) if not np.isnan(avg_lead) else None
            }
    
    # Peak performance
    val_dices = [ep.get('val_dice') for ep in epochs if 'val_dice' in ep]
    peak_dice = max(val_dices) if val_dices else None
    peak_epoch = None
    if peak_dice:
        for ep in epochs:
            if ep.get('val_dice') == peak_dice:
                peak_epoch = ep['epoch']
                break
    
    return {
        'run': log_path.stem,
        'is_fct': data['is_fct'],
        'total_epochs': len(epochs),
        'convergence_90pct': conv_90,
        'convergence_95pct': conv_95,
        'final_loss': epochs[-1]['loss'],
        'peak_dice': peak_dice,
        'peak_epoch': peak_epoch,
        'overfitting': overfit,
        'fct_components': fct_metrics
    }

def compare_groups(results):
    """Compare vanilla vs FCT dynamics."""
    vanilla = [r for r in results if not r['is_fct']]
    fct = [r for r in results if r['is_fct']]
    
    def group_stats(group, key):
        vals = [r[key] for r in group if r.get(key) is not None]
        if not vals:
            return None
        return {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals)),
            'n': len(vals)
        }
    
    return {
        'vanilla': {
            'convergence_90': group_stats(vanilla, 'convergence_90pct'),
            'convergence_95': group_stats(vanilla, 'convergence_95pct'),
            'final_loss': group_stats(vanilla, 'final_loss'),
            'peak_dice': group_stats(vanilla, 'peak_dice')
        },
        'fct': {
            'convergence_90': group_stats(fct, 'convergence_90pct'),
            'convergence_95': group_stats(fct, 'convergence_95pct'),
            'final_loss': group_stats(fct, 'final_loss'),
            'peak_dice': group_stats(fct, 'peak_dice')
        }
    }

def main():
    root = Path('/home/yassine/projects/Polyp-PVT')
    log_files = sorted(root.glob('logs_*.txt'))
    
    print(f"Found {len(log_files)} log files")
    
    results = []
    for log_path in log_files:
        try:
            analysis = analyze_run(log_path)
            if analysis:
                results.append(analysis)
                print(f"✓ {log_path.name}")
        except Exception as e:
            print(f"✗ {log_path.name}: {e}")
    
    # Group comparison
    comparison = compare_groups(results)
    
    output = {
        'per_run': results,
        'comparison': comparison,
        'summary': {
            'total_runs': len(results),
            'vanilla_runs': len([r for r in results if not r['is_fct']]),
            'fct_runs': len([r for r in results if r['is_fct']])
        }
    }
    
    output_path = root / 'measurement_H_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nWrote results to {output_path}")
    print(f"Analyzed {len(results)} runs: {output['summary']['vanilla_runs']} vanilla, {output['summary']['fct_runs']} FCT")
    
    # Quick summary
    if comparison['vanilla']['convergence_90'] and comparison['fct']['convergence_90']:
        v_conv = comparison['vanilla']['convergence_90']['mean']
        f_conv = comparison['fct']['convergence_90']['mean']
        print(f"\nConvergence (90%): vanilla {v_conv:.1f} epochs, FCT {f_conv:.1f} epochs")
    
    if comparison['vanilla']['peak_dice'] and comparison['fct']['peak_dice']:
        v_dice = comparison['vanilla']['peak_dice']['mean']
        f_dice = comparison['fct']['peak_dice']['mean']
        print(f"Peak Dice: vanilla {v_dice:.4f}, FCT {f_dice:.4f}")

if __name__ == '__main__':
    main()
