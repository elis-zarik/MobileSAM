import time
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from mobile_sam import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator

model_type = "vit_t"
checkpoint_path = "weights/mobile_sam.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
mobile_sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
mobile_sam.to(device=device)
mobile_sam.eval()
print(f"Model loaded on: {device}")

image_path = "app/assets/picture1.jpg"  
image_bgr = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
h, w, _ = image_rgb.shape

predictor = SamPredictor(mobile_sam)
t0 = time.perf_counter()
predictor.set_image(image_rgb)
enc_time = time.perf_counter() - t0
input_point = np.array([[w // 2, h // 2]])
input_label = np.array([1])
t1 = time.perf_counter()
masks, scores, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=True)
dec_time = time.perf_counter() - t1
best_idx = int(np.argmax(scores))
best_mask = masks[best_idx]
print(f"Image Encoder time: {enc_time:.3f}s | Mask Decoder time: {dec_time:.4f}s | Best IoU: {scores[best_idx]:.4f}")

mask_generator = SamAutomaticMaskGenerator(mobile_sam)
t2 = time.perf_counter()
auto_masks = mask_generator.generate(image_rgb)
auto_time = time.perf_counter() - t2
print(f"Automatic segmentation: found {len(auto_masks)} masks in {auto_time:.3f}s")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].imshow(image_rgb)
axes[0].scatter(input_point[:, 0], input_point[:, 1], color='lime', marker='*', s=250, edgecolor='black')
axes[0].set_title("Original Image + Point Prompt")
axes[0].axis("off")

axes[1].imshow(image_rgb)
color_mask = np.zeros((*best_mask.shape, 4))
color_mask[best_mask] = [0.1, 0.6, 1.0, 0.55]
axes[1].imshow(color_mask)
axes[1].set_title(f"Point Segmentation (IoU={scores[best_idx]:.3f})")
axes[1].axis("off")

axes[2].imshow(image_rgb)
sorted_masks = sorted(auto_masks, key=lambda x: x['area'], reverse=True)
overlay = np.zeros((*image_rgb.shape[:2], 4))
rng = np.random.RandomState(42)
for ann in sorted_masks:
    m = ann['segmentation']
    overlay[m] = np.concatenate([rng.random(3), [0.45]])
axes[2].imshow(overlay)
axes[2].set_title(f"Auto Segmentation ({len(auto_masks)} masks)")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("mobilesam_demo_result.png", dpi=150)
plt.show()