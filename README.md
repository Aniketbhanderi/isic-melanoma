# ISIC 2020 Melanoma Classification

Binary classification of dermoscopic images (**melanoma** vs. **benign**) on the
[SIIM-ISIC 2020](https://www.kaggle.com/c/siim-isic-melanoma-classification) training set,
extended with external melanomas from **ISIC-DICM-17k**.

The project moves from a logistic-regression baseline on raw pixels to fine-tuned ImageNet
backbones with patient metadata (age, sex, anatomical site), and finally to a model trained on
ISIC 2020 **plus** DICM melanomas. All steps share one patient-level split, one cached image
array, and one evaluation script.

## Results

| Model | AUROC | Recall | Precision | F1 | Acc. |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.809 | 0.369 | 0.077 | 0.128 | 0.908 |
| CNN v1 (2 layers) | 0.742 | 0.183 | 0.047 | 0.075 | 0.920 |
| CNN v2 (3 layers) | 0.831 | 0.390 | 0.069 | 0.117 | 0.896 |
| EfficientNet-B0 | 0.890 | **0.927** | 0.051 | 0.097 | 0.699 |
| ResNet-50 | **0.929** | 0.488 | **0.231** | **0.314** | **0.963** |

Test set A: 4,674 images (4,592 benign, 82 melanoma). Logistic regression used its own
patient-level split (6,660 test images).

| Model | Test | AUROC | Recall | Prec. | F1 | Acc. |
|---|---|---:|---:|---:|---:|---:|
| ResNet-50 | A | 0.929 | 0.488 | 0.231 | 0.314 | 0.963 |
| ResNet-50 + metadata | A | 0.905 | 0.707 | 0.117 | 0.201 | 0.901 |
| EfficientNet-B0 + metadata | A | 0.912 | 0.646 | 0.265 | 0.376 | 0.962 |
| EfficientNet-B0 + metadata + DICM | B | **0.980** | **0.805** | **0.590** | **0.751** | **0.973** |

Test set B: 4,632 images (4,550 benign, 82 melanoma) from an earlier version of the same split.

AUROC is threshold-free; recall, precision, F1 and accuracy depend on the operating point,
which was chosen on validation data. With ~1.8% melanoma prevalence, "always benign" already
scores ~0.98 accuracy — compare models on AUROC, recall and precision. The per-run JSON files
in `artifacts/` use an argmax decision rule, so their threshold-dependent values differ from
the operating points above.

## Data and splits

- Labels and duplicate groups: `ISIC_2020_Training_GroundTruth_v2.csv`, `ISIC_2020_Training_Duplicates.csv`.
- Images are read directly from `ISIC_2020_Training_JPEG.zip`, resized (short side → 256,
  Lanczos), center-cropped to 256×256 and stored as `uint8` `(32701, 256, 256, 3)` (~6.4 GB).
- Duplicate removal keeps one image per group: **33,126 → 32,701**.
- Patient-level split (seed 42), 70/15/15 train/validation/test, frozen as:

| File | Images | Melanoma | Patients |
|---|---:|---:|---:|
| `first_version_split_train.csv` | 28,027 | 499 | 1,761 |
| `first_version_split_test.csv` | 4,674 | 82 | 295 |

Columns: `image_name, patient_id, sex, age_approx, anatom_site_general_challenge, diagnosis,
benign_malignant, target` (`target=1` = melanoma). `train.py` re-derives a validation fold from
the training CSV with 5-fold `StratifiedGroupKFold`, so patients never cross a fold.

## Files

| Path | Purpose |
|---|---|
| `preprocess_jpeg.ipynb` | Dedup, patient split, 256×256 image cache, frozen CSVs |
| `preprocess_dicm.py` | ISIC-DICM-17k cache (melanoma vs. benign melanocytic proliferation) |
| `synthetic-data.py` | Holdout-safe merge of ISIC train split + DICM melanomas |
| `isic_utils.py` | Shared dataset, transforms, model builder, metrics, bootstrap CIs |
| `linear-model.ipynb` | Logistic regression on 16×16 RGB pixels and on HOG features |
| `train_lightweight_cnn*.ipynb` | CNN v1/v2 from scratch (validation-only and test runs) |
| `resnet_50_isic_finetune.ipynb`, `efficientnet_b0_isic_finetune.ipynb` | Fine-tuning notebooks |
| `train.py` / `test.py` | CLI training (backbone + optional metadata) and evaluation |
| `predict_isic_dicom_test.py` | Inference on the unlabeled official ISIC DICOM test set |
| `tests/test_dataset_merge.py` | Unit tests for the merge logic |
| `attribution.txt` | Data contributors, required by the ISIC license |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pydicom joblib    # DICOM inference and linear-model.ipynb only
```

Put `ISIC_2020_Training_JPEG.zip`, `ISIC_2020_Training_GroundTruth_v2.csv` and
`ISIC_2020_Training_Duplicates.csv` in the repository root; the DICM steps also need
`isic-dicm-17k.csv` and `images_isic-dicm-17k/`.

## Reproduce

1. **Cache.** Run `preprocess_jpeg.ipynb` → `artifacts/jpeg_256/` (`images_uint8.npy`,
   `metadata.csv`, `manifest.json`) plus the two split CSVs. The cache cell is resumable.
2. **Baselines.** `linear-model.ipynb` (writes `artifacts/test_metrics.json`,
   `artifacts/hog_logistic_test_metrics.json`) and the two lightweight-CNN notebooks
   (`validation_summary.csv`, `test_summary.csv`).
3. **Image-only models.** `resnet_50_isic_finetune.ipynb` (`MODEL_NAME='resnet50'`,
   `IMG_SIZE=224`, AdamW `lr=2e-4`, 15 epochs, patience 5), or the CLI:

   ```bash
   python train.py --backbone resnet50 --no-use-metadata --output artifacts/resnet50_melanoma_model.pt
   ```

4. **EfficientNet-B0 + metadata.**

   ```bash
   python train.py --backbone efficientnet_b0 --output artifacts/efficientnet_melanoma_model.pt
   python test.py --checkpoint artifacts/efficientnet_melanoma_model.pt \
       --cache-dir artifacts/jpeg_256 --test-csv first_version_split_test.csv \
       --output-metrics artifacts/efficientnet_test_metrics.json
   ```

   Useful flags: `--backbone resnet50|efficientnet_b0..b7`, `--fold 0..4`, `--epochs`,
   `--image-size`, `--batch-size`, `--no-pretrained`, `--no-use-metadata`, `--no-amp`.

5. **ISIC-DICM-17k.**

   ```bash
   python preprocess_dicm.py
   python train.py --cache-dir artifacts/preprocessed_dicm17k --output artifacts/efficientnet_dicm17k_model.pt
   python test.py --checkpoint artifacts/efficientnet_dicm17k_model.pt \
       --cache-dir artifacts/jpeg_256 --output-metrics artifacts/dicm_model_isic_test_metrics.json
   ```

6. **ISIC + DICM (best model).**

   ```bash
   python synthetic-data.py --dry-run && python synthetic-data.py
   python train.py --cache-dir artifacts/preprocessed_train_plus_dicm_melanoma \
       --output artifacts/efficientnet_train_plus_dicm_melanoma_model.pt
   python test.py --checkpoint artifacts/efficientnet_train_plus_dicm_melanoma_model.pt \
       --cache-dir artifacts/preprocessed_train_plus_dicm_melanoma \
       --output-metrics artifacts/combined_test_metrics.json
   ```

`synthetic-data.py` generates no images: it copies the ISIC training rows and appends DICM
melanomas, excluding every image and patient id found in the test split or the official ISIC
metadata. It expects the base cache in the older `artifacts/preprocessed_train` layout
(`cache_manifest.json`, `clean_metadata.csv`); rename `manifest.json`/`metadata.csv` if you
start from the notebook cache (`train.py` and `test.py` read either layout).

**Artifacts.** `artifacts/test_metrics.json` (AUROC 0.809), `artifacts/efficientnet_test_metrics.json`
(0.912), `resnet50_test_metrics.json` (0.905), `artifacts/dicm_model_isic_test_metrics.json`
(0.860), `artifacts/efficientnet_train_plus_dicm_melanoma_test_metrics.json` (0.910),
`artifacts/combined_test_metrics.json` (0.980). Trained weights: `resnet50_melanoma_model.pt`
and four `.pt` files under `artifacts/`. Image caches are git-ignored.

**Tests.** `python -m unittest tests.test_dataset_merge -v` (needs numpy, pandas, Pillow, tqdm).

## Limitations

- Research code, not a diagnostic tool.
- Only 82 melanomas in the test set: one case moves recall by ~1.2 points, so sub-0.01 AUROC
  differences are noise.
- Patient-level splitting cannot rule out visually duplicated lesions across splits, and many
  DICM records lack patient ids, so leakage is possible there.
- The official ISIC 2020 test labels are not public, so `predict_isic_dicom_test.py` only writes
  predictions.

ISIC 2020 contributors listed in `attribution.txt` must be credited in any use of the data;
ISIC-DICM-17k is distributed under its own license. AI assistance was used for implementation
guidance, debugging and documentation; all reported results come from the runs described above.
