import numpy as np
from torch import Tensor


class Metrics:
    def __init__(self, classes: int, mean_classes: list[int], ignore_index: int = 255):
        self.counts = np.zeros((classes, classes), dtype=np.int64)
        self.indices = list(mean_classes)
        if not self.indices or len(set(self.indices)) != len(self.indices) or not set(self.indices) <= set(range(classes)):
            raise ValueError("Expected unique class indices within the label range")
        self.ignore = ignore_index

    def update(self, prediction: Tensor, target: Tensor) -> None:
        if prediction.shape != target.shape:
            raise ValueError("Label and prediction grids differ")
        n = len(self.counts)
        y, x = target.detach().cpu().numpy(), prediction.detach().cpu().numpy()
        valid = y != self.ignore
        y, x = y[valid].astype(np.int64), x[valid].astype(np.int64)
        if np.any((x < 0) | (x >= n) | (y < 0) | (y >= n)):
            raise ValueError("Unexpected class index")
        self.counts += np.bincount(n * y + x, minlength=n * n).reshape(n, n)

    def compute(self) -> dict:
        tp = self.counts.diagonal().astype(float)
        actual = self.counts.sum(axis=1)
        combined = actual + self.counts.sum(axis=0)
        pixels = int(actual.sum())

        def scores(num, den):
            ratio = np.divide(num, den, out=np.full_like(tp, np.nan), where=den > 0)
            selected = ratio[self.indices]
            mean = float(np.nanmean(selected)) if np.any(np.isfinite(selected)) else None
            return mean, [float(x) if np.isfinite(x) else None for x in ratio]

        miou, iou = scores(tp, combined - tp)
        mf1, f1 = scores(2 * tp, combined)
        return {
            "oa": float(tp.sum() / pixels) if pixels else None,
            "miou": miou, "mean_f1": mf1, "per_class_iou": iou, "per_class_f1": f1,
            "mean_classes": self.indices, "class_support": actual.tolist(),
            "valid_pixels": pixels, "confusion_matrix": self.counts.tolist(),
        }
