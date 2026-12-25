"""Pretrained VisDrone YOLO: normal prediction plus a differentiable score
function for the attacks. No training anywhere.

Checkpoint: mshamrai/yolov8m-visdrone (Hugging Face). Its classes are
['pedestrian', 'people', 'bicycle', 'car', ...]; person ids are found by name.
"""
import numpy as np
import torch
import torch.nn.functional as F

PERSON_NAMES = {"pedestrian", "people"}


class Detector:
    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.25,
                 iou: float = 0.45, device: str = "cuda"):
        from ultralytics import YOLO  # imported here so tests can run without it

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.yolo = YOLO(weights)
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        names = self.yolo.names  # {class_id: name}
        self.person_ids = [i for i, n in names.items() if n.lower() in PERSON_NAMES]
        if len(self.person_ids) != 2:
            raise ValueError(f"Expected pedestrian+people classes, got names={names}")
        self.n_classes = len(names)

        # Raw network for gradients. Weights are frozen: we only optimise pixels.
        self.net = self.yolo.model.to(self.device).float().eval()
        for prm in self.net.parameters():
            prm.requires_grad_(False)

    # ------------------------------------------------------------------ predict
    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """Person detections on one RGB uint8 image -> (N, 5): x1, y1, x2, y2, conf."""
        bgr = np.ascontiguousarray(rgb[..., ::-1])  # Ultralytics expects BGR numpy input
        res = self.yolo.predict(bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                classes=self.person_ids, device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()[:, None]
        return np.concatenate([xyxy, conf], axis=1).astype(np.float32)

    # --------------------------------------------------------- differentiable
    def _letterbox(self, x: torch.Tensor) -> torch.Tensor:
        """Resize (keep aspect) so the long side is imgsz, pad to a multiple of 32.
        Differentiable, so gradients reach the original-resolution pixels."""
        _, _, h, w = x.shape
        r = self.imgsz / max(h, w)
        nh, nw = int(round(h * r)), int(round(w * r))
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        ph, pw = (32 - nh % 32) % 32, (32 - nw % 32) % 32
        # pad with the grey value Ultralytics uses (114/255)
        return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=114 / 255)

    def person_scores(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) RGB in [0, 1] at native resolution.
        Returns (B, A): highest person-class score for every anchor."""
        out = self.net(self._letterbox(x))
        pred = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4 + nc, A) for YOLOv8
        if pred.dim() != 3 or pred.shape[1] != 4 + self.n_classes:
            raise RuntimeError(
                f"Unexpected YOLO output shape {tuple(pred.shape)}; this code expects a "
                "YOLOv8-style head (B, 4+nc, anchors). Check the Ultralytics version.")
        cls = pred[:, 4:, :]                     # already sigmoid-ed in eval mode
        return cls[:, self.person_ids, :].amax(dim=1)
