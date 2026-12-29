![FPQuant — Fingerprint phenomics at population scale](assets/overview.svg)

<p align="center">
  <a href="https://doi.org/10.1016/j.patcog.2025.112808"><strong>Paper</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#model-inference">Model inference</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**FPQuant** quantifies fingerprint morphology for population studies. This repository provides the core inference and ridge measurement code accompanying [Han et al., *Pattern Recognition* (2026)](https://doi.org/10.1016/j.patcog.2025.112808).

| Module | Implementation | Output |
|:--|:--|:--|
| [FPCM](fpquant/classifier.py) | Residual network for pattern classification | Six pattern classes |
| [SPDM](fpquant/landmarks.py) | Fingerprint detection and pattern-specific landmark localization | Core and delta coordinates |
| [MPQM](fpquant/morphometry.py) | Connected components along core–delta segments | Ridge counts, segment lengths and mean spacing in pixels |

This release covers a subset of the phenotypes in the paper. Training pipelines, cohort analyses and pretrained weights are excluded.

## Quick start

From the repository root, run `python -m pip install .`. The measurement module needs only NumPy and OpenCV. This example uses five synthetic dark bands and two supplied landmarks.

```python
import numpy as np
from fpquant import quantify

image = np.full((64, 96), 255, dtype=np.uint8)
for x in range(16, 81, 16):
    image[:, x - 1:x + 2] = 0

result = quantify(image, pattern=3, landmarks=[(8, 32), (88, 32)], hand="left")
segment = result.segments[0]
print(segment.ridge_count, segment.length_px, segment.spacing_px)
# 5 80 16.0
```

Use upright grayscale images with dark ridges and pixel coordinates in `(x, y)` order. Supply no landmarks for arches (codes 1–2), two for loops (3–4), three for simple whorls (5) and four for double whorls (6). The code orders landmarks from left to right.

An arch has a count of zero. For other patterns, each core is paired with each delta. Spacing is the segment length in pixels divided by its ridge count, or `None` for zero crossings.

## Model inference

With compatible local weights, `predict` combines all three modules. Reuse the models across images.

<details>
<summary>Dependencies, checkpoints and inference example</summary>

The reference environment used PyTorch 1.10.1, torchvision 0.11.2, MMCV 2.0.0rc4 with compiled operators, MMEngine 0.9.0, [MMDetection 3.0.0](https://github.com/open-mmlab/mmdetection) and [MMPose 1.0.0](https://github.com/open-mmlab/mmpose). Match MMCV to your PyTorch and CUDA build.

Load only trusted local checkpoints. The classifier accepts a NumPy `.npz` state dictionary or a PyTorch state dictionary with `weights_only` support. The landmark models use `fingerprint.pth` (detector), `jixing.pth` (loop), `jiandou.pth` (simple whorl) and `shuangdou.pth` (double whorl).

```python
from fpquant import predict
from fpquant.classifier import PatternClassifier
from fpquant.landmarks import LandmarkDetector

classifier = PatternClassifier("weights/classifier.npz")
detector = LandmarkDetector("weights")

def analyze(image, hand=None):
    return predict(image, classifier, detector, hand=hand)
```

The classifier expects a two-dimensional `uint8` image at least 128 pixels on each side. Provide `hand="left"` or `hand="right"` to distinguish radial and ulnar loops. The synthetic tests run with `python -m unittest discover -s tests`.

</details>

## Data availability

The NSPT fingerprint data are restricted under informed consent and ethics approval. Requests may be directed to the lead contact identified in the paper for ethical review. Please keep scans, participant identifiers and model outputs out of public issues and pull requests.

## Citation

Han Z, Shi Y, Zhang Z, et al. **[FPQuant: A deep learning-based scalable framework for fingerprint phenomics quantification in large-scale biometric population studies](https://doi.org/10.1016/j.patcog.2025.112808)**. *Pattern Recognition* **173** (2026), 112808.

[DOI](https://doi.org/10.1016/j.patcog.2025.112808) · [BibTeX](FPQuant.bib) · [Citation metadata](CITATION.cff)
