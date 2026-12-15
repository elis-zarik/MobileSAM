import time
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator

model_type = "vit_t"
checkpoint_path = "weights/mobile_sam.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
mobile_sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
mobile_sam.to(device=device)
mobile_sam.eval()
print(f"Model loaded on: {device}")

image_path = "app/assets/picture1.jpg"
image_bgr = cv2.imread(image_path)
if image_bgr is None:
    raise FileNotFoundError(f"Image not found: {image_path}")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
h, w, _ = image_rgb.shape
total_area = h * w
mask_generator = SamAutomaticMaskGenerator(model=mobile_sam, points_per_side=16, pred_iou_thresh=0.86, stability_score_thresh=0.92)
t0 = time.perf_counter()
baseline_masks = mask_generator.generate(image_rgb)
base_time = time.perf_counter() - t0

def get_tiles(img_h, img_w, rows=2, cols=2, overlap=0.15):
    tile_h = int(np.ceil(img_h / rows))
    tile_w = int(np.ceil(img_w / cols))
    ov_h = int(tile_h * overlap)
    ov_w = int(tile_w * overlap)
    tiles = []
    for r in range(rows):
        for c in range(cols):
            y1 = max(0, r * tile_h - ov_h)
            y2 = min(img_h, (r + 1) * tile_h + ov_h)
            x1 = max(0, c * tile_w - ov_w)
            x2 = min(img_w, (c + 1) * tile_w + ov_w)
            tiles.append((x1, y1, x2, y2))
    return tiles

def deduplicate_masks(masks_list, iou_thresh=0.5):
    sorted_m = sorted(masks_list, key=lambda x: x['predicted_iou'], reverse=True)
    kept = []
    for cand in sorted_m:
        cx1, cy1, cx2, cy2 = cand['global_bbox']
        is_dup = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k['global_bbox']
            if cx2 <= kx1 or kx2 <= cx1 or cy2 <= ky1 or ky2 <= cy1:
                continue
            ux1, uy1 = min(cx1, kx1), min(cy1, ky1)
            ux2, uy2 = max(cx2, kx2), max(cy2, ky2)
            m1 = cand['segmentation'][uy1:uy2, ux1:ux2]
            m2 = k['segmentation'][uy1:uy2, ux1:ux2]
            inter = np.logical_and(m1, m2).sum()
            if inter == 0:
                continue
            union = np.logical_or(m1, m2).sum()
            if inter / union > iou_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept

t1 = time.perf_counter()
tiles = get_tiles(h, w, rows=2, cols=2, overlap=0.15)
all_tile_masks = []

for idx, (x1, y1, x2, y2) in enumerate(tiles, start=1):
    tile_img = image_rgb[y1:y2, x1:x2]
    tile_masks = mask_generator.generate(tile_img)
    print(f"Tile {idx}/4 [{x1}:{x2}, {y1}:{y2}] -> {len(tile_masks)} raw masks")
    for ann in tile_masks:
        if ann['area'] == 0:
            continue
        global_mask = np.zeros((h, w), dtype=bool)
        global_mask[y1:y2, x1:x2] = ann['segmentation']
        bx, by, bw, bh = ann['bbox']
        gx1, gy1 = int(x1 + bx), int(y1 + by)
        gx2, gy2 = min(w, int(gx1 + bw)), min(h, int(gy1 + bh))
        all_tile_masks.append({
            'segmentation': global_mask,
            'area': ann['area'],
            'predicted_iou': ann['predicted_iou'],
            'global_bbox': (gx1, gy1, gx2, gy2)
        })
tiled_masks = deduplicate_masks(all_tile_masks, iou_thresh=0.5)
tiled_time = time.perf_counter() - t1

small_thresh = 0.01 * total_area
base_small = sum(1 for m in baseline_masks if m['area'] < small_thresh)
tiled_small = sum(1 for m in tiled_masks if m['area'] < small_thresh)
base_iou = float(np.mean([m['predicted_iou'] for m in baseline_masks])) if baseline_masks else 0.0
tiled_iou = float(np.mean([m['predicted_iou'] for m in tiled_masks])) if tiled_masks else 0.0

print("\n Tiling Improvement Comparison")
print(f"Baseline (Full Image) | Masks: {len(baseline_masks):<4} | Small (<1%): {base_small:<4} | Mean IoU: {base_iou:.4f} | Time: {base_time:.2f}s")
print(f"Tiled (2x2 + 15% ov)  | Masks: {len(tiled_masks):<4} | Small (<1%): {tiled_small:<4} | Mean IoU: {tiled_iou:.4f} | Time: {tiled_time:.2f}s")
print(f"Gain in total masks: +{len(tiled_masks) - len(baseline_masks)} | Gain in small objects: +{tiled_small - base_small}")

def build_overlay(img_shape, masks_list, seed=42):
    sorted_m = sorted(masks_list, key=lambda x: x['area'], reverse=True)
    overlay = np.zeros((img_shape[0], img_shape[1], 4))
    rng = np.random.RandomState(seed)
    for ann in sorted_m:
        overlay[ann['segmentation']] = np.concatenate([rng.random(3), [0.5]])
    return overlay


fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].imshow(image_rgb)
axes[0].axvline(w // 2, color='yellow', linestyle='--', linewidth=1.5)
axes[0].axhline(h // 2, color='yellow', linestyle='--', linewidth=1.5)
axes[0].set_title("Original Image (2x2 Tiling Grid)")
axes[0].axis("off")
axes[1].imshow(image_rgb)
axes[1].imshow(build_overlay(image_rgb.shape, baseline_masks))
axes[1].set_title(f"Baseline MobileSAM\n({len(baseline_masks)} masks, {base_small} small)")
axes[1].axis("off")
axes[2].imshow(image_rgb)
axes[2].imshow(build_overlay(image_rgb.shape, tiled_masks))
axes[2].set_title(f"Tiled MobileSAM (2x2)\n({len(tiled_masks)} masks, {tiled_small} small)")
axes[2].axis("off")
plt.tight_layout()
plt.savefig("mobilesam_tiling_comparison.png", dpi=150)
plt.show()