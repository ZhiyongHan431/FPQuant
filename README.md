![FPQuant — Fingerprint phenomics at population scale](assets/overview.svg)

<p align="center">
  <a href="https://doi.org/10.1016/j.patcog.2025.112808"><strong>Paper</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#model-inference">Model inference</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**FPQuant** measures fingerprint morphology for population studies. This repository accompanies [Han et al., *Pattern Recognition* (2026)](https://doi.org/10.1016/j.patcog.2025.112808).

| Module | Method | Output |
|:--|:--|:--|
| [Pattern classification](fpquant/classifier.py) | Grayscale ResNet-18 and class-weighted focal loss | Six pattern classes |
| [Singular point detection](fpquant/landmarks.py) | CSPNeXt backbone with separate x and y coordinate classifiers | Core and delta locations |
| [Morphometry](fpquant/morphometry.py) | Depth-first search along core–delta segments and [calibrated measurements](fpquant/measurements.py) | Ridge counts, distances, whorl geometry, local density and pair breadth |

This release covers selected methods from the paper. It excludes study data, trained weights and cohort analyses. The synthetic examples test the computations independently of the study results.

## Quick start

Run `python -m pip install .` from the repository root. The example uses NumPy and OpenCV to count five synthetic bands between two landmarks.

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

Use upright grayscale images with dark ridges and `(x, y)` pixel coordinates. Supply one core for an arch (codes 1–2), two points for a loop (3–4), three for a simple whorl (5) and four for a double whorl (6).

<details>
<summary>Measurement conventions and calibration</summary>

The batch workflow assigns landmark roles in left-to-right order. Code 3 places the core on the left, code 4 on the right. Supply `hand="left"` or `hand="right"` to distinguish ulnar and radial loops. For whorls, the outer points are deltas. Tied x coordinates are rejected. Each core is paired with both deltas in left-to-right order.

**Ridge count (RC).** A 3 × 3 Gaussian filter precedes thresholding at 128. An iterative depth-first search counts eight-connected foreground components on a one-pixel segment. Arches have a conventional count of zero. The original integer segment length divided by RC gives `spacing_px`, undefined at zero crossings.

**Physical units.** Supply the effective pixels per inch of the input after any resampling. The code assumes square pixels. With `ppi`, each segment includes `length_mm` computed from the unrounded landmarks. Without calibration, this field is `None`.

The following reference measurements implement the definitions in Table 1. Select the region and transect explicitly. This example assigns the synthetic image a resolution of 254 ppi.

```python
from fpquant import ridge_density, mprb_mm

rd = ridge_density(image, top_left=(8, 6), ppi=254)
print(rd.count_per_25_mm2, rd.ridges_per_mm2)  # 3 0.12
print(round(mprb_mm(image, (8, 32), (88, 32), ppi=254), 2))  # 1.6
```

- **RD** counts crossings on a diagonal of a 5 × 5 mm square. Choose `diagonal="ascending"` for the other diagonal.
- **MPRB** divides the calibrated distance between furrow centres by the number of intervening ridge–furrow pairs. Choose a transect perpendicular to stable local ridge flow. Core–delta spacing alone does not establish this measurement.
- **Whorl geometry** returns one entry in `result.geometry` per core. Major angles are measured from the normal to the delta line and named by the corresponding delta. The bisector reports the position of the normal through the triangle incenter relative to the core. The entry is `None` for a degenerate triangle or a core that projects outside the delta segment.

These measurement conventions and the single-core arch interface are reference implementations. The original study checkpoints and cohort-specific sampling positions are unavailable in this release.

</details>

## Model inference

With compatible local weights, `predict` combines all three modules. Reuse the models across images.

<details>
<summary>Dependencies, checkpoints and model interfaces</summary>

Install the classifier with `python -m pip install ".[classifier]"` in a compatible PyTorch environment. The original landmark stack used PyTorch 1.10.1, torchvision 0.11.2, MMCV 2.0.0rc4 with compiled operators, MMEngine 0.9.0, [MMDetection 3.0.0](https://github.com/open-mmlab/mmdetection) and [MMPose 1.0.0](https://github.com/open-mmlab/mmpose). Match MMCV to the PyTorch and CUDA build.

```python
from fpquant import predict
from fpquant.classifier import PatternClassifier
from fpquant.landmarks import LandmarkDetector

classifier = PatternClassifier("weights/classifier.npz")
detector = LandmarkDetector("weights")

def analyze(image, hand=None, ppi=None):
    return predict(image, classifier, detector, hand=hand, ppi=ppi)
```

**FPCM.** The default grayscale ResNet-18 accepts a two-dimensional `uint8` image of at least 128 × 128 pixels. Load a trusted `ResNet18().state_dict()` with the `net.` prefix as NumPy `.npz` or a PyTorch state dictionary with `weights_only` support. The earlier six-block classifier requires `architecture="legacy"`. Confirm the class order of any supplied checkpoint.

For training, `FocalLoss(class_counts, gamma=2)` implements Eq. (1) using the full training set counts in output order. Targets are zero-based. Inference returns codes 1 through 6.

**SPDM.** The [inference configuration](fpquant/configs.py) uses RTMDet for cropping, a 7 × 7 projection as shown in Fig. 2 and a fixed coordinate split ratio of 2 as selected in Fig. 4C. Supply trusted local checkpoints for the detector (`fingerprint.pth`) and the required landmark heads.

| Pattern | Checkpoint | Points |
|:--|:--|--:|
| Arch | `arch.pth` | 1 |
| Loop | `jixing.pth` | 2 |
| Simple whorl | `jiandou.pth` | 3 |
| Double whorl | `shuangdou.pth` | 4 |

Arch localization requires a separately trained one-point checkpoint. For count-only use, pass `detect_arch=False` to skip arch localization. The returned core list is then empty for arches.

Run `python -m unittest discover -s tests` for synthetic checks. Classifier tests require the optional PyTorch dependencies.

</details>

## Data availability

The NSPT fingerprint data are restricted under informed consent and ethics approval. Requests may be directed to the lead contact identified in the paper for ethical review. Please keep scans, participant identifiers and model outputs out of public issues and pull requests.

## Citation

Han Z, Shi Y, Zhang Z, et al. **[FPQuant: A deep learning-based scalable framework for fingerprint phenomics quantification in large-scale biometric population studies](https://doi.org/10.1016/j.patcog.2025.112808)**. *Pattern Recognition* **173** (2026), 112808.

[DOI](https://doi.org/10.1016/j.patcog.2025.112808) · [BibTeX](FPQuant.bib) · [Citation metadata](CITATION.cff)
