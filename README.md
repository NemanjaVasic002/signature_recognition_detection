# Offline Signature Forgery Detection

A pipeline for **offline handwritten signature verification**: it extracts signatures from smartphone photos of signed paper, then classifies each one as `original` or `fake` using a convolutional neural network (PyTorch).

Built as a seminar paper at the School of Electrical Engineering, University of Belgrade (ETF), 2025. Mentor: Prof. Dr. Ana Gavrovska.

---

## How it works

```
Photo of signed paper
        │
        ▼
 Multi-Scale Retinex          (reduces shadows / uneven lighting)
        │
        ▼
 HSV "value" thresholding     (threshold picked from the image histogram)
        │
        ▼
 Connected-component labeling (Suzuki–Abe contour following)
        │
        ▼
 Cropper + Judger             (filter segments by size, aspect ratio, ink ratio)
        │
        ▼
 Name + surname combined into one 512×1124 grayscale image
        │
        ▼
 CNN classifier  ──►  original (0) / fake (1)
```

### 1. Signature detection
- **Preprocessing:** Multi-Scale Retinex on the L channel of the LAB image to suppress shadows. Gamma correction and morphological dilation were tried and dropped (dilation distorted stroke shape).
- **Thresholding:** Otsu and similar automatic methods were not reliable on this data, so the lower threshold on the HSV *value* channel is set manually just before the histogram peak (typically 110–200; ~180 for mechanical pencil, ~140 for ballpoint pen). `histogram.py` helps choose it.
- **Segmentation & filtering:** connected-component labeling via the [`signature_detect`](https://pypi.org/project/signature-detect/) library (`Loader`, `Extractor`, `Cropper`, `Judger`). Segments are kept if their width:height ratio is within 1:4 and the share of ink pixels is between 10% and 90%.
- **Assembly:** the name and surname regions are resized and joined with a 100 px white gap into a single image of 512×1124 px.

### 2. Verification model
`SignatureCNN` (`nn.py`) – a small CNN on grayscale 1×512×1124 input:

| Block | Layers | Output channels |
|-------|--------|-----------------|
| 1 | Conv3×3 → ReLU → MaxPool2 | 8 |
| 2 | Conv3×3 → ReLU → MaxPool2 | 16 |
| 3 | Conv3×3 → ReLU → MaxPool2 | 32 |
| 4 | Conv3×3 → ReLU → MaxPool2 | 64 |
| Head | Flatten → Linear(256) → ReLU → Dropout(0.5) → Linear(1) → Sigmoid | – |

Loss: `BCELoss`, optimizer: Adam (lr = 1e-3), batch size 64.

---

## Repository structure

| File | Purpose |
|------|---------|
| `main.py` | Entry point – runs detection, dataset building, training and evaluation (steps are commented in/out) |
| `signatureDetection.py` | Full signature extraction pipeline for a single photo |
| `retinex.py` | Single- and multi-scale Retinex filter |
| `histogram.py` | Plots the intensity histogram to help choose the threshold |
| `imageFromlist.py` | Helpers for converting mask arrays to/from images |
| `signaturePolymerization.py` | Combines name + surname crops into one full-signature image |
| `datasetsCreation.py` | `SignatureDataset` (PyTorch `Dataset`) and `resizeSignatures` |
| `resize.py` | One-off script to resize a single image to 1124×512 |
| `nn.py` | `SignatureCNN` model definition |
| `trainining.py` | Training loop; saves weights to `model526.pth` |
| `test.py` | Evaluation loop; prints predictions and accuracy |

---

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install torch torchvision opencv-python numpy pandas pillow matplotlib signature-detect
```

## Usage

> Paths in `main.py` are currently hard-coded for a Windows machine – change them to your own folders first.

**1. Extract signatures from a photo**
```python
from signatureDetection import signatureDetection
signatureDetection(image_path, save_dir, "NV12", preprocessed_output_dir)
```
Detection parameters (`low_threshold`, `outlier_weight`, `outlier_bias`, `amplfier`, `min_area_size`, `min_region_size`) are set inside `signatureDetection.py` and usually need tuning per image (lighting, pen type, camera distance, resolution).

**2. Combine name + surname into a full signature**
```python
from signaturePolymerization import combineMatchingImages
combineMatchingImages(folder11, folder12, folder21, folder22, output_folder)
```

**3. Prepare the dataset CSV**

The first column is the image filename **without** extension (`.jpg` is appended automatically), the second is the label:

```csv
filename,label
NV1_combined,original
NV2_combined,fake
```

**4. Train and evaluate**
```python
from trainining import training
from test import test

training("train.csv", "path/to/train_images", epochs=26)
test("test.csv", "path/to/test_images")
```

---

## Dataset

- 30 photographs of handwritten signatures: 15 originals and 15 forgeries, from 13 volunteers (aged 20–24), collected between December 2024 and July 2025.
- Six different cameras (one 50 MP, the rest ≤ 12 MP); image sizes range from 715×289 to 8160×3768 px.
- Signed in mechanical pencil (0.75 mm lead) or ballpoint pen on white paper; some images contain heavy shadows (6 images) or bluish lighting (4 images).

The dataset is not included in this repository.

## Results

Evaluation used **5-fold cross-validation** (24 training / 6 test images per fold). With so few samples, treat these numbers as indicative only.

| Model | Epochs | Accuracy | Precision | Recall |
|-------|--------|----------|-----------|--------|
| CNN (this repo) | 10 | 56.7% | 53.6% | 100% |
| CNN (this repo) | 26 | 86.7% | 78% | 100% |
| Siamese network* | 10 | 68.3% | 77% | 49% |
| Siamese network* | 26 | 85% | 91% | 75.8% |

"Positive" = predicted `original`. All of the CNN's errors are forgeries accepted as originals, which is the more costly error type for this task.

\* Siamese and Triplet results come from the paper. In it, the CNN is also compared with a Siamese network (absolute difference of 256-d embeddings → sigmoid, BCE loss) and a Triplet network (128-d embeddings, Triplet Margin Loss with margin 1.0, Euclidean distance threshold). Both metric-learning approaches separated forgeries better than the plain classifier, with the triplet network performing best when the anchor sample was well chosen. The code for those two models is not part of this repository.

## Known limitations

- Detection parameters need manual tuning for most images; some signatures come out fragmented, or name and surname are detected separately.
- Thresholding can slightly deform strokes (missing parts of letters).
- Images with bluish lighting were handled worse.
- Very small dataset – the model can overfit and results vary with random initialization.
- Large input images are slow to process (up to ~5 min for 8160×3768 px).

## Future work

- Collect more samples and reduce the CNN size.
- Automate threshold and parameter selection.
- Run the pipeline on mobile devices.

## Author

**Nemanja Vasić** – Telecommunications and IT, School of Electrical Engineering, University of Belgrade

## References

1. T. A. Farag and A. A. El-Sayed, "Offline signature recognition using convolutional neural network," *Procedia Computer Science*, vol. 170, 2020.
2. E. H. Land, "The Retinex theory of color vision," *Scientific American*, vol. 237, no. 6, 1977.
3. S. Suzuki and K. Abe, "Topological structural analysis of digitized binary images by border following," *CVGIP*, vol. 30, no. 1, 1985.
4. F. Chang, C. J. Chen, C. J. Lu, "A linear-time component-labeling algorithm using contour tracing technique," *CVIU*, vol. 93, no. 2, 2004.
