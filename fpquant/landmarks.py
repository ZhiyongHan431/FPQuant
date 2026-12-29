"""Optional OpenMMLab inference for a single grayscale fingerprint."""

from pathlib import Path
from typing import Union

import numpy as np

from .configs import detector_config, pose_config


_POSE_MODELS = {
    1: ("arch.pth", 1),
    2: ("arch.pth", 1),
    3: ("jixing.pth", 2),
    4: ("jixing.pth", 2),
    5: ("jiandou.pth", 3),
    6: ("shuangdou.pth", 4),
}


def _load_model(path: Path, config: dict, device: str):
    if not path.is_file():
        if path.name == "arch.pth":
            raise FileNotFoundError(
                "Arch core localization requires an optional, separately trained "
                f"one-point RTMPose-X checkpoint at {path}."
            )
        raise FileNotFoundError(f"Missing local checkpoint: {path}")

    try:
        from mmdet.registry import MODELS as detectors
        from mmengine.config import Config
        from mmengine.model.utils import revert_sync_batchnorm
        from mmengine.registry import DefaultScope
        from mmengine.runner import load_checkpoint
        from mmpose.registry import MODELS as estimators
    except ImportError as exc:
        raise ImportError(
            "Landmark inference requires MMDetection, MMPose, MMEngine "
            "and MMCV with compiled operations."
        ) from exc

    cfg = Config(config)
    registry = detectors if cfg.default_scope == "mmdet" else estimators
    with DefaultScope.overwrite_default_scope(cfg.default_scope):
        model = revert_sync_batchnorm(registry.build(cfg.model))
    load_checkpoint(model, str(path), map_location="cpu", strict=True)
    model.cfg = cfg
    if cfg.default_scope == "mmpose":
        # Mirroring preserves each landmark's identity in all three heads.
        model.dataset_meta = dict(flip_indices=list(range(cfg.model.head.out_channels)))
    return model.to(device).eval()


def _best_box(result, height: int, width: int) -> np.ndarray:
    from mmpose.evaluation.functional import nms

    try:
        predictions = result.pred_instances.cpu().numpy()
        boxes = np.asarray(predictions.bboxes, dtype=np.float32)
        scores = np.asarray(predictions.scores, dtype=np.float32)
        labels = np.asarray(predictions.labels, dtype=np.float32)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("Malformed fingerprint detection result.") from exc
    if (scores.ndim != 1 or labels.shape != scores.shape
            or boxes.shape != (scores.size, 4)):
        raise ValueError("Inconsistent detection boxes, scores or labels.")

    valid = (labels == 0) & (scores > 0.5) & (scores <= 1)
    valid &= np.isfinite(boxes).all(axis=1)
    boxes = np.clip(boxes, 0, [width, height, width, height])
    # The original pose pipeline uses integer pixel bounds.
    valid &= (np.trunc(boxes[:, 2:]) > np.trunc(boxes[:, :2])).all(axis=1)
    if not valid.any():
        raise ValueError("No valid fingerprint detected above confidence 0.5.")
    candidates = np.column_stack((boxes[valid], scores[valid]))
    best = nms(candidates, 0.3)[0]
    return np.trunc(candidates[best, :4]).astype(np.float32)


class LandmarkDetector:
    """Load trusted local checkpoints and cache each pose model on first use.

    Patterns 1 and 2 share an optional single-core model named arch.pth.
    This interface requires a compatible checkpoint supplied by the caller.
    """

    def __init__(self, weights_dir: Union[str, Path], device: str = "cpu"):
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.device = device
        self._detector = _load_model(
            self.weights_dir / "fingerprint.pth", detector_config(), device
        )
        self._poses = {}

    def _infer(self, image, pose):
        from mmdet.apis import inference_detector
        from mmengine.registry import DefaultScope
        from mmpose.apis import inference_topdown

        bgr = np.repeat(image[:, :, None], 3, axis=2)
        with DefaultScope.overwrite_default_scope("mmdet"):
            box = _best_box(inference_detector(self._detector, bgr), *image.shape)
        with DefaultScope.overwrite_default_scope("mmpose"):
            return inference_topdown(pose, bgr, box[None, :])

    def __call__(self, image: np.ndarray, pattern: int) -> np.ndarray:
        """Return unsorted (x, y) points in the original image coordinate system."""
        if (not isinstance(image, np.ndarray) or image.ndim != 2
                or image.dtype != np.uint8 or not image.size):
            raise ValueError("Expected a nonempty 2-D uint8 grayscale image.")
        if (isinstance(pattern, bool) or not isinstance(pattern, (int, np.integer))
                or pattern not in _POSE_MODELS):
            raise ValueError("Expected an integer pattern from 1 to 6.")

        filename, count = _POSE_MODELS[pattern]
        if filename not in self._poses:
            self._poses[filename] = _load_model(
                self.weights_dir / filename, pose_config(count), self.device
            )
        results = self._infer(image, self._poses[filename])
        if not isinstance(results, (tuple, list)) or len(results) != 1:
            raise ValueError("Expected one pose result for the selected fingerprint.")
        try:
            points = np.asarray(results[0].pred_instances.keypoints, dtype=np.float32)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("Malformed landmark coordinates.") from exc
        if points.shape != (1, count, 2) or not np.isfinite(points).all():
            raise ValueError(f"Expected {count} finite landmark pairs.")
        return points[0]
