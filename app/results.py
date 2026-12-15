"""Numbers shown in the app, copied from the notebook outputs (no model is retrained or re-evaluated here).

Test-set values: 09_final_evaluation (3,133 test images, 95% bootstrap CIs from 1,000 resamples).
Validation values: 03_baseline to 08b_no_box_control. Grad-CAM agreement: 07_gradcam.
"""
import pandas as pd

MODELS = ["Small CNN, box", "DenseNet, box (main)", "DenseNet, lungs only", "DenseNet, whole image", "DenseNet, no lungs", "DenseNet, no box"]

# metric -> model -> (value, CI low, CI high), test set
TEST = {
    "accuracy": [(0.883, 0.872, 0.894), (0.925, 0.915, 0.933), (0.917, 0.907, 0.927), (0.948, 0.940, 0.956), (0.919, 0.909, 0.928), (0.876, 0.865, 0.888)],
    "macro F1": [(0.884, 0.871, 0.896), (0.925, 0.914, 0.935), (0.914, 0.902, 0.924), (0.951, 0.942, 0.959), (0.929, 0.918, 0.938), (0.898, 0.887, 0.908)],
    "F1 COVID": [(0.864, 0.840, 0.888), (0.917, 0.898, 0.933), (0.874, 0.850, 0.896), (0.969, 0.956, 0.980), (0.956, 0.941, 0.969), (0.945, 0.930, 0.958)],
    "F1 Lung_Opacity": [(0.849, 0.831, 0.865), (0.905, 0.889, 0.918), (0.900, 0.883, 0.914), (0.928, 0.915, 0.940), (0.883, 0.867, 0.899), (0.818, 0.797, 0.837)],
    "F1 Normal": [(0.907, 0.896, 0.917), (0.937, 0.927, 0.945), (0.936, 0.928, 0.945), (0.952, 0.944, 0.960), (0.923, 0.914, 0.933), (0.879, 0.867, 0.891)],
    "F1 Viral Pneumonia": [(0.916, 0.885, 0.942), (0.942, 0.916, 0.964), (0.945, 0.919, 0.967), (0.957, 0.933, 0.975), (0.952, 0.929, 0.972), (0.950, 0.928, 0.972)],
    "mean ROC AUC": [(0.977, 0.974, 0.981), (0.988, 0.986, 0.991), (0.987, 0.985, 0.990), (0.993, 0.991, 0.995), (0.986, 0.984, 0.989), (0.977, 0.974, 0.980)],
}


def test_table(metric):
    """One metric for all models as a DataFrame with value, low and high."""
    return pd.DataFrame(TEST[metric], index=MODELS, columns=["value", "low", "high"])


# Paired differences on the same bootstrap resamples (test set)
PAIRED = pd.DataFrame(
    [
        ("Whole image − box", "macro F1", 0.026, 0.016, 0.036),
        ("Whole image − box", "F1 COVID", 0.052, 0.034, 0.072),
        ("Box − lungs only", "macro F1", 0.011, -0.001, 0.023),
        ("Box − lungs only", "F1 COVID", 0.043, 0.017, 0.067),
    ],
    columns=["comparison", "metric", "difference", "low", "high"],
)

# Main model, classification report on the test set
MAIN_REPORT = pd.DataFrame(
    {"precision": [0.922, 0.893, 0.942, 0.945], "recall": [0.912, 0.917, 0.931, 0.940],
     "F1": [0.917, 0.905, 0.937, 0.942], "images": [502, 902, 1529, 200]},
    index=["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"],
)
COVID_SENS = (0.912, 0.887, 0.935)
COVID_SPEC = (0.985, 0.981, 0.989)

# Recall per source group, validation set (reports/val_predictions_no_box.csv; report Tables 5 and 6)
RECALL_BY_GROUP = pd.DataFrame(
    [[0.93, 0.96, 0.94, 0.94],
     [0.92, 0.90, 0.86, 0.82],
     [0.93, 0.97, 0.93, 0.84],
     [0.97, 0.99, 0.98, 0.96],
     [0.94, 0.97, 0.96, 0.96]],
    index=["COVID sources | COVID", "RSNA | Lung_Opacity", "RSNA | Normal", "Kermany | Normal", "Kermany | Viral Pneumonia"],
    columns=["Box (main)", "Whole image", "No lungs", "No box"],
)

# Validation macro F1 of every model tried
VALIDATION = pd.DataFrame(
    [
        ("03", "Majority class (always Normal)", "none", 0.164),
        ("03", "Logistic regression, C tuned", "32 × 32 thumbnail, box", 0.731),
        ("03", "Logistic regression, same C", "32 × 32 thumbnail, whole image", 0.691),
        ("03", "Logistic regression, same C", "32 × 32 thumbnail, lungs only", 0.646),
        ("04", "Small CNN from scratch", "box", 0.886),
        ("05", "DenseNet121, head only", "box", 0.788),
        ("05", "DenseNet121, last block fine-tuned", "box", 0.867),
        ("05", "DenseNet121, all layers fine-tuned (main)", "box", 0.932),
        ("05b", "Main model, seed 1", "box", 0.935),
        ("05b", "Main model, seed 2", "box", 0.932),
        ("06", "DenseNet121, all layers fine-tuned", "lungs only", 0.914),
        ("06", "DenseNet121, all layers fine-tuned", "whole image", 0.955),
        ("08", "DenseNet121, all layers fine-tuned (control)", "whole image, lungs blacked out", 0.930),
        ("08b", "DenseNet121, all layers fine-tuned (control)", "whole image, box blacked out", 0.892),
    ],
    columns=["notebook", "model", "input", "validation macro F1"],
)

# Grad-CAM: median Spearman correlation of the 7 x 7 maps, box model against another model (validation set,
# images where both predict the same class), on the same image and on a random image of the same group
GRADCAM_AGREEMENT = pd.DataFrame(
    [[0.50, 0.30, 0.52, 0.27],
     [0.33, 0.07, 0.33, 0.08],
     [0.21, 0.08, 0.21, 0.09],
     [0.11, 0.04, 0.30, 0.12],
     [0.34, 0.24, 0.55, 0.36],
     [0.27, 0.11, 0.32, 0.13]],
    index=["COVID sources | COVID", "RSNA | Lung_Opacity", "RSNA | Normal", "Kermany | Normal", "Kermany | Viral Pneumonia", "All images"],
    columns=pd.MultiIndex.from_product([["box vs lungs only", "box vs whole image"], ["same image", "random image"]]),
)

# Published results (report Table 6)
LITERATURE = pd.DataFrame(
    [
        ("Apostolopoulos & Mpesiana, 2020", "mixed collections (1,442)", 3, "10-fold CV", "Accuracy 94.7%"),
        ("Arias-Londoño et al., 2020", "mixed collections (>70,000)", 3, "Held-out test", "Balanced accuracy 94% (full), 81% (lung crop), 88% (segmented)"),
        ("Chowdhury et al., 2020", "mixed collections (3,487)", 3, "5-fold CV", "Accuracy 97.9%"),
        ("Khan et al., 2020", "mixed collections (1,251)", 4, "4-fold CV", "Accuracy 89.6%"),
        ("Ozturk et al., 2020", "mixed collections (1,125)", 3, "5-fold CV", "Accuracy 87.0%"),
        ("Wang et al., 2020", "COVIDx (13,975)", 3, "Held-out test", "Accuracy 93.3%"),
        ("Bashar et al., 2021", "this dataset (21,165)", 4, "Split not stated", "Accuracy 95.6%"),
        ("Rahman et al., 2021", "mixed collections (18,479)", 3, "5-fold CV", "Accuracy 96.3% (full), 95.1% (segmented)"),
        ("Teixeira et al., 2021", "mixed collections (2,678)", 3, "Held-out and cross-source", "Macro F1 0.92 (full), 0.88 (segmented); 0.74 across sources"),
        ("Khan et al., 2022", "this dataset (21,165)", 4, "Random split", "Accuracy 96.1%"),
        ("Azad et al., 2023", "this dataset, 1,340 per class", 4, "5-fold CV", "F1 94.9%"),
        ("Constantinou et al., 2023", "COVID-QU-Ex (33,920)", 3, "Held-out test", "Macro F1 0.96"),
        ("Islam et al., 2023", "this dataset, 1,000 per class", 4, "Random split", "Accuracy 93%"),
        ("This project", "this dataset, duplicates removed (20,883)", 4, "Held-out test, 95% CI", "Macro F1 0.93 (box), 0.95 (whole); accuracy 0.95 (whole)"),
    ],
    columns=["Study", "Data (images)", "Classes", "Evaluation", "Reported result"],
)

# Errors of the main model (box) per true source group, validation set (report Table 5)
ERRORS_BY_GROUP = pd.DataFrame(
    [[501, 465, 36, "–", "36", "0"],
     [201, 195, 6, "4", "–", "2"],
     [201, 189, 12, "9", "–", "3"],
     [902, 826, 76, "62", "13", "1"],
     [1327, 1236, 91, "59", "32", "0"],
     [3132, 2911, 221, "134 (61%)", "81 (37%)", "6 (3%)"]],
    index=["COVID sources | COVID", "Kermany | Normal", "Kermany | Viral Pneumonia", "RSNA | Lung_Opacity", "RSNA | Normal", "Total"],
    columns=["images", "correct", "errors", "within one source", "COVID ↔ RSNA", "Kermany ↔ adults"],
)
