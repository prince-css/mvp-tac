import re
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image


# ============================================================
# CONFIG
# ============================================================
CKPT_PATH = "best_resnet_gru_2class_re2.pt"   # <-- change if needed
TEST_ROOT = Path("./test2")               # test/tumor_1/*.png, test/tumor_2/*.png
OUT_DIR = Path("./test_outputs_re")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Model settings (must match training)
NUM_CLASSES = 2
CLIP_LEN = 10
IMG_SIZE = 160
GRU_HIDDEN = 256

# Inference behavior
STRIDE = 1                # run inference every frame once buffer is full
EMA_ALPHA = 0.0            # 0 disables smoothing; set 0.3 if you want smoother text

# Class label mapping
ID_TO_LABEL = {0: "60A", 1: "50A"}

# Video writing
FPS_OUT = 30
FOURCC = cv2.VideoWriter_fourcc(*"mp4v")

# Circle ROI (apply BEFORE feeding model)
CIRCLE_ROI = {
    "ref_width": 1280,
    "ref_height": 720,
    "center_x": 613,
    "center_y": 399,
    "radius": 273,
    "auto_scale": True,   # keep True if your test frames may differ in size
}


# ============================================================
# Helpers
# ============================================================
FRAME_NUM_RE = re.compile(r"(\d+)$")

def frame_sort_key(p: Path):
    m = FRAME_NUM_RE.search(p.stem)
    return int(m.group(1)) if m else p.name

def ema_update(prev, new, alpha):
    if alpha <= 0.0:
        return new
    if prev is None:
        return new.copy()
    return (1 - alpha) * prev + alpha * new


# ============================================================
# Circle crop (BGR -> RGB square crop with black outside circle)
# ============================================================
def apply_circle_crop_bgr(frame_bgr: np.ndarray, roi: dict) -> np.ndarray:
    """
    Crop to circle ROI, mask outside to black.
    Returns square RGB uint8 image.
    """
    h, w = frame_bgr.shape[:2]
    cx, cy, r = roi["center_x"], roi["center_y"], roi["radius"]

    if roi.get("auto_scale", True):
        sx = w / float(roi["ref_width"])
        sy = h / float(roi["ref_height"])
        cx *= sx
        cy *= sy
        r *= 0.5 * (sx + sy)

    cx, cy, r = int(round(cx)), int(round(cy)), int(round(r))

    left = max(cx - r, 0)
    top = max(cy - r, 0)
    right = min(cx + r, w)
    bot = min(cy + r, h)

    crop = frame_bgr[top:bot, left:right].copy()  # BGR

    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    py, px = side - ch, side - cw
    if py or px:
        crop = np.pad(
            crop,
            ((py // 2, py - py // 2),
             (px // 2, px - px // 2),
             (0, 0)),
            mode="constant",
            constant_values=0
        )

    side = crop.shape[0]
    rr = min(r, side // 2)
    c = side // 2
    yy, xx = np.ogrid[:side, :side]
    mask = (xx - c) ** 2 + (yy - c) ** 2 <= rr ** 2
    crop[~mask] = 0  # black outside circle

    return crop[..., ::-1]  # RGB


# ============================================================
# Model definition (same family as training)
# ============================================================
class ResNetGRU(nn.Module):
    def __init__(self, num_classes=2, hidden=256):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(base.children())[:-1])  # [B,512,1,1]
        self.gru = nn.GRU(input_size=512, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, num_classes))

    def forward(self, x):
        # x: [B,T,C,H,W]
        B, T, C, H, W = x.shape
        f = self.encoder(x.reshape(B*T, C, H, W)).flatten(1).reshape(B, T, -1)
        out, _ = self.gru(f)
        return self.head(out[:, -1, :])


def load_model(ckpt_path: str, device: torch.device):
    model = ResNetGRU(num_classes=NUM_CLASSES, hidden=GRU_HIDDEN).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ============================================================
# Preprocess (after circle crop)
# ============================================================
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def preprocess_rgb(rgb_uint8: np.ndarray) -> torch.Tensor:
    return eval_tf(Image.fromarray(rgb_uint8))


@torch.no_grad()
def infer_probs(model, device, clip_tensor_TCHW: torch.Tensor) -> np.ndarray:
    x = clip_tensor_TCHW.unsqueeze(0).to(device)  # [1,T,3,H,W]
    logits = model(x)[0]
    return torch.softmax(logits, dim=0).cpu().numpy()


def overlay_text(frame_bgr: np.ndarray, text_lines, y0=35, dy=35):
    out = frame_bgr.copy()
    y = y0
    for line in text_lines:
        cv2.putText(out, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        y += dy
    return out


def process_one_folder(model, device, folder: Path):
    images = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]],
        key=frame_sort_key
    )
    if not images:
        raise RuntimeError(f"No images found in {folder}")

    # Determine output video size from first frame (we will save CROPPED+OVERLAY frames)
    first_bgr = cv2.imread(str(images[0]))
    if first_bgr is None:
        raise RuntimeError(f"Failed to read {images[0]}")

    first_rgb_circ = apply_circle_crop_bgr(first_bgr, CIRCLE_ROI)  # RGB square
    first_disp_bgr = first_rgb_circ[..., ::-1]                     # BGR square
    h, w = first_disp_bgr.shape[:2]

    out_path = OUT_DIR / f"{folder.name}_pred.mp4"
    writer = cv2.VideoWriter(str(out_path), FOURCC, FPS_OUT, (w, h))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed. Try changing codec to XVID/avi.")

    buf = deque(maxlen=CLIP_LEN)
    probs_ema = None

    for img_path in images:
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            continue

        # 1) Circle crop (RGB square)
        rgb_circ = apply_circle_crop_bgr(frame_bgr, CIRCLE_ROI)

        # 2) Preprocess for model
        x = preprocess_rgb(rgb_circ)
        buf.append(x)

        # 3) Decide label text
        if len(buf) < CLIP_LEN:
            #hihihihihihi
            continue
            # lines = [
            #     "Pred_class: BUFFERING",
            #     f"Buffer: {len(buf)}/{CLIP_LEN}"
            # ]
        else:
            clip = torch.stack(list(buf), dim=0)  # [T,3,H,W]
            probs = infer_probs(model, device, clip)
            probs_ema = ema_update(probs_ema, probs, EMA_ALPHA)
            probs_use = probs if probs_ema is None else probs_ema

            pred_id = int(np.argmax(probs_use))
            conf = float(np.max(probs_use))
            label = ID_TO_LABEL[pred_id]

            top2 = np.argsort(-probs_use)[:2]
            t1, t2 = int(top2[0]), int(top2[1])

            # lines = [
            #     f"Pred_class: {label}   Conf: {conf:.2f}",
            #     f"Top2: {ID_TO_LABEL[t1]}={probs_use[t1]:.2f}  {ID_TO_LABEL[t2]}={probs_use[t2]:.2f}"
            # ]
            #hihihihihi
            lines = [
                f"{label}",
            ]

        # 4) Overlay on the CROPPED frame (display only cropped)
        disp_bgr = rgb_circ[..., ::-1]  # RGB->BGR
        disp_bgr = overlay_text(disp_bgr, lines)

        # 5) Write to video
        writer.write(disp_bgr)

    writer.release()
    print(f"[OK] Saved: {out_path.resolve()}")


def main():
    device = torch.device("cpu")
    model = load_model(CKPT_PATH, device)
    print(f"Loaded model: {CKPT_PATH}")

    subfolders = sorted([p for p in TEST_ROOT.iterdir() if p.is_dir()])
    if not subfolders:
        raise RuntimeError(f"No subfolders found under {TEST_ROOT.resolve()}")

    for folder in subfolders:
        process_one_folder(model, device, folder)


if __name__ == "__main__":
    main()