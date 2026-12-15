# COVID-19 chest X-ray classification: does a high score mean the model sees the disease?

A DenseNet121 classifies chest X-rays into COVID, Lung_Opacity, Normal and Viral Pneumonia with **0.93 macro F1** on a held-out test set. Control experiments show that a large part of this score comes from the image source, not from the lungs.

## Data

[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) (Kaggle): 21,165 PNG chest X-rays with lung masks.

| Class | Images | Source |
|---|---|---|
| Viral Pneumonia | 1,345 | Kermany (children) |
| Lung_Opacity | 6,012 | RSNA |
| Normal | 10,192 | RSNA, Kermany (children) |
| COVID | 3,616 | six COVID collections |

Lung_Opacity and Viral Pneumonia each have a Normal class from the same source as a control. COVID has none.

## Method

- Corrected wrong source labels in the metadata and removed 282 duplicate images (20,883 left).
- Five inputs per image: box around the lungs (main), lungs only, whole image, and two controls with the lungs or the whole box blacked out.
- Stratified 70/15/15 split. Augmentation: small rotations, zoom-out and brightness changes.
- Models: logistic regression baseline, a small CNN, and DenseNet121 transfer learning.
- Evaluation: macro F1 with 95% bootstrap confidence intervals, errors per source group, controls, Grad-CAM.

## Main results

- Test macro F1: **0.93** [0.91, 0.94] (box), **0.95** (whole image).
- Validation, without the lungs or the box: **0.93** and **0.89**, against 0.96 for the whole image.
- Only the RSNA pair (same source) clearly needed the lung region: without the box, recall fell from 90% to 82% (Lung_Opacity) and from 97% to 84% (Normal). The other groups lost at most 3 points.
- 61% of the main model's errors stay within one source. Only 3% confuse children (Kermany) with adults.

**Main message:** a high score on a public chest X-ray collection can be misleading. Unless the data, the sources and the model's behaviour are checked from several angles, it does not show that a model detects the disease.

## Training curves

![Loss and validation macro F1 per epoch for the six neural networks](figures/training_curves.png)

The small CNN has its own axis scale.

## Repository

| Path | Content |
|---|---|
| `notebooks/01_eda` | Data exploration, metadata check, duplicates |
| `notebooks/02_preprocessing` | Labels, duplicates, image regions, split |
| `notebooks/03_baseline` | Logistic regression baseline |
| `notebooks/04_cnn` | Small CNN |
| `notebooks/05_transfer`, `05b_seed_runs` | DenseNet121 (box), 3 seeds |
| `notebooks/06_regions` | Box vs lungs only vs whole image |
| `notebooks/07_gradcam` | Grad-CAM average heatmaps and agreement |
| `notebooks/08_no_lungs_control`, `08b_no_box_control` | Control experiments |
| `notebooks/09_final_evaluation` | Test set, confidence intervals, paired differences |
| `app/` | Streamlit presentation |
| `reports/` | Validation predictions |
| `figures/` | Figures from the notebooks |

Notebooks 04 to 09 ran on Kaggle (GPU). Each one is self-contained on purpose, so it can run on its own there.

## Run the app

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The dataset and trained models are not in the repository because of their size, so the demo and the example images do not work from a clone.

## Report

[COVID-19 Chest X-ray Classification Final Report.pdf](COVID-19%20Chest%20X-ray%20Classification%20Final%20Report.pdf)
