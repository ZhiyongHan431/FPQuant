"""Six-class fingerprint pattern recognition at the original image resolution."""

from collections import OrderedDict
from inspect import signature
from math import isfinite
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ResNet18(nn.Module):
    """Grayscale ResNet-18 for the six patterns in Fig. 2 of Han et al."""

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18

        # Both torchvision APIs construct the network without downloading weights.
        if "weights" in signature(resnet18).parameters:
            self.net = resnet18(weights=None)
        else:
            self.net = resnet18(pretrained=False)
        self.net.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        self.net.fc = nn.Linear(512, 6, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class FocalLoss(nn.Module):
    """Implementation of Eq. (1) in Han et al. using training-set class counts.

    Supply counts in logit order. Training targets are zero-based class indices.
    The weight for class c is N / (M * n_c), where N is the total training count.
    """

    def __init__(self, class_counts: Sequence[int], gamma: float = 2.0):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float64).detach()
        if (counts.ndim != 1 or counts.numel() < 2 or not torch.isfinite(counts).all()
                or (counts <= 0).any() or (counts != counts.floor()).any()):
            raise ValueError("Supply a positive training count for each class.")
        if not isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and nonnegative.")
        self.gamma = gamma
        self.register_buffer("alpha", counts.sum() / (counts.numel() * counts))

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Average the weighted focal terms over the batch."""
        if logits.ndim != 2 or logits.shape[1] != self.alpha.numel():
            raise ValueError("Expected one logit column per class.")
        if targets.shape != (len(logits),) or not len(logits) or targets.dtype != torch.long:
            raise ValueError("Expected one int64 class index per sample in a nonempty batch.")
        log_p = F.log_softmax(logits, dim=1).gather(1, targets[:, None]).squeeze(1)
        alpha = self.alpha.to(log_p)[targets]
        return -(alpha * (-torch.expm1(log_p)).pow(self.gamma) * log_p).mean()


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        # The original checkpoint includes projections even for identity skips.
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        y = self.relu1(self.bn1(self.conv1(x)))
        y = self.relu2(self.bn2(self.conv2(y)))
        if x.shape[1] != y.shape[1]:
            x = self.shortcut(x)
        return y + x


class DownSample(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 2, stride=2, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)


class LegacyResNet(nn.Module):
    """Earlier six-block model for legacy checkpoints only."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Sequential(OrderedDict([
            ("conv0", nn.Conv2d(1, 32, 2, stride=2, bias=False)),
            ("norm0", nn.BatchNorm2d(32)),
            ("relu0", nn.ReLU(inplace=True)),
        ]))
        self.block_1 = ResBlock(32, 32)
        self.down_1 = DownSample(32, 64)
        self.block_2 = ResBlock(64, 64)
        self.down_2 = DownSample(64, 128)
        self.block_3 = ResBlock(128, 128)
        self.down_3 = DownSample(128, 256)
        self.block_4 = ResBlock(256, 256)
        self.down_4 = DownSample(256, 512)
        self.block_5 = ResBlock(512, 512)
        self.down_5 = DownSample(512, 1024)
        self.block_6 = ResBlock(1024, 512)
        self.down_6 = DownSample(512, 512)
        self.classifier = nn.Sequential(OrderedDict([
            ("linear0", nn.Linear(512, 256)),
            ("relu0", nn.ReLU()),
            ("linear2", nn.Linear(256, 128)),
            ("relu2", nn.ReLU()),
            ("linear4", nn.Linear(128, 6)),
        ]))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight)
            elif isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pre(x)
        x = self.down_1(self.block_1(x))
        x = self.down_2(self.block_2(x))
        x = self.down_3(self.block_3(x))
        x = self.down_4(self.block_4(x))
        x = self.down_5(self.block_5(x))
        x = self.down_6(self.block_6(x))
        return self.classifier(F.adaptive_avg_pool2d(x, 1).flatten(1))


def _load_weights(path: Path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: torch.from_numpy(archive[key]) for key in archive.files}
    if path.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("Expected a .npz, .pt or .pth state dictionary.")
    if "weights_only" not in signature(torch.load).parameters:
        raise RuntimeError(
            f"PyTorch {torch.__version__} lacks weights_only loading. "
            "Use a .npz state dictionary or PyTorch 1.13 or later."
        )
    return torch.load(path, map_location="cpu", weights_only=True)


class PatternClassifier:
    """Load a trusted local state dictionary and predict one-based pattern codes.

    The default is ResNet-18. Use architecture="legacy" for the six-block model.
    """

    def __init__(self, weights: Union[str, Path], device: str = "cpu", *,
                 architecture: str = "resnet18"):
        models = {"resnet18": ResNet18, "legacy": LegacyResNet}
        if architecture not in models:
            raise ValueError("architecture must be 'resnet18' or 'legacy'.")
        self.device = torch.device(device)
        state = _load_weights(Path(weights))
        self.model = models[architecture]()
        # BatchNorm otherwise fills missing counters in unversioned archives.
        if state.keys() != self.model.state_dict().keys():
            raise RuntimeError(f"State dictionary keys do not match {architecture}.")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> int:
        """Return a code from 1 to 6 for a two-dimensional uint8 image."""
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Expected a uint8 NumPy array.")
        if image.ndim != 2 or min(image.shape) < 128:
            raise ValueError("Expected a grayscale image of at least 128 × 128 pixels.")
        pixels = torch.from_numpy(image.copy()).to(self.device, dtype=torch.float32)
        logits = self.model(pixels.div_(255.0)[None, None])
        return logits.argmax(dim=1).item() + 1
