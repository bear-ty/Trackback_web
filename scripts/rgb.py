"""Synchronized RGB crops and per-frame paper-style face pixelation."""

import pickle
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from studio import W, H


class SourceVideo:
    def __init__(self, src, ids, emdb, rich, rich_features):
        self.kind, self.ids = src["kind"], ids
        self.capture = None
        if self.kind == "EMDB":
            self.root = emdb / src["subject"] / src["action"]
            with (self.root / (src["recording"] + "_data.pkl")).open("rb") as f:
                kp = pickle.load(f)["kp2d"][ids, :, :2]
            self.face = kp[:, 15]
        else:
            indices = ids - src["first"]
            if self.kind == "RICH":
                self.root = rich / src["take"] / src["cam"]
                self.camera = int(src["cam"].split("_")[-1])
                kfile = rich_features / src["id"] / "rgb_preproc.pt"
            else:
                kfile = src["kp"]
                self.capture = cv2.VideoCapture(src["video"])
                if not self.capture.isOpened():
                    raise ValueError(src["video"])
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, int(ids[0]))
                self.last_id = int(ids[0]) - 1
            kp = torch.load(kfile, map_location="cpu", weights_only=False)["kp2d"][
                indices, :, :2
            ].numpy()
            self.face = kp[:, :5].mean(1)
        if not np.isfinite(kp).all():
            raise ValueError("Missing crop/face landmarks")
        low, high = kp.min(1), kp.max(1)
        self.centers = gaussian_filter1d((low + high) / 2, 4, axis=0, mode="nearest")
        self.size = np.max(high - low, axis=1)
        self.half = float(np.quantile(self.size, 0.99) * 0.66)

    def frame(self, i):
        idx = int(self.ids[i])
        if self.capture is not None:
            while self.last_id < idx:
                ok, self.last = self.capture.read()
                if not ok:
                    raise ValueError(f"Undecodable video frame {idx}")
                self.last_id += 1
            photo = self.last.copy()
        else:
            path = (
                self.root / "images" / f"{idx:05d}.jpg"
                if self.kind == "EMDB"
                else self.root / f"{idx:05d}_{self.camera:02d}.jpeg"
            )
            photo = cv2.imread(str(path))
            if photo is None:
                raise ValueError(path)
        h, w = photo.shape[:2]
        x, y = np.rint(self.face[i]).astype(int)
        # Include the entire head even when it turns away from the camera.
        r = max(6, int(0.118 * max(self.size[i], 0.16 * h)))
        region = photo[max(0, y - r) : min(h, y + r), max(0, x - r) : min(w, x + r)]
        if not region.size:
            raise ValueError(f"Face outside input {idx}")
        region[:] = cv2.resize(
            cv2.resize(region, (4, 4), interpolation=cv2.INTER_AREA),
            (region.shape[1], region.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        height = int(min(2 * self.half, h))
        width = round(height * W / H)
        cx, cy = self.centers[i]
        left = int(np.clip(cx - width / 2, 0, max(0, w - width)))
        top = int(np.clip(cy - height / 2, 0, h - height))
        crop = photo[top : top + height, left : left + width]
        if width > w:
            pad = (width - w) // 2
            crop = cv2.copyMakeBorder(
                crop, 0, 0, pad, width - w - pad, cv2.BORDER_CONSTANT, value=(246, 245, 241)
            )
        return cv2.cvtColor(
            cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )

    def close(self):
        if self.capture is not None:
            self.capture.release()
