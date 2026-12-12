"""Accumulate |frame_t - frame_{t-k}| over an idle video into a motion heat map next to a reference frame."""
import sys
import imageio.v2 as imageio
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 6
r = imageio.get_reader(src)
frames = [f.astype(np.float32) for f in r]
acc = np.zeros(frames[0].shape[:2], np.float32)
for i in range(k, len(frames)):
    acc += np.abs(frames[i] - frames[i - k]).mean(axis=2)
acc /= max(1, len(frames) - k)
heat = np.clip(acc * 6.0, 0, 255).astype(np.uint8)
ref = frames[len(frames) // 2].astype(np.uint8)
over = ref.copy()
over[..., 0] = np.maximum(over[..., 0], heat)
over[..., 1] = (over[..., 1] * (1 - heat / 255.0 * 0.7)).astype(np.uint8)
over[..., 2] = (over[..., 2] * (1 - heat / 255.0 * 0.7)).astype(np.uint8)
Image.fromarray(np.concatenate([ref, over], axis=0)).save(dst, quality=90)
print("mean motion", float(acc.mean()), "p99", float(np.percentile(acc, 99)))
