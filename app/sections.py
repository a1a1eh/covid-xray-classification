"""One render function per page of the presentation."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st

import core
import results as R

BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#6b7280"


def _ci_bar(df, title, highlight=None, xrange=(0.8, 1.0)):
    """Horizontal dot plot with 95% CI whiskers."""
    colors = [ORANGE if name == highlight else BLUE for name in df.index]
    fig = go.Figure(go.Scatter(
        x=df["value"], y=df.index, mode="markers+text", marker=dict(size=11, color=colors),
        text=[f"{v:.2f}" for v in df["value"]], textposition="top center",
        error_x=dict(type="data", symmetric=False, array=df["high"] - df["value"],
                     arrayminus=df["value"] - df["low"], thickness=2, width=6),
    ))
    fig.update_layout(title=title, height=330, margin=dict(l=10, r=10, t=50, b=30),
                      xaxis=dict(range=list(xrange), title="test set, 95% bootstrap CI"),
                      yaxis=dict(autorange="reversed"))
    return fig


# ---------------------------------------------------------------- 1. Introduction
def introduction():
    st.title("COVID-19 chest X-ray classification")
    st.markdown("#### Do the models see the disease, or the source of the image?")
    st.caption("Alaleh Sadraee · Data Scientist program, Liora (DataScientest) · mentor Vincent Lalanne · 15 December 2026")

    st.subheader("Context")
    st.markdown(
        "- Chest X-rays are fast, cheap and available almost everywhere; during COVID-19, many groups trained models to detect COVID on them automatically.\n"
        "- Hundreds of papers reported **95 to 99% accuracy** in detecting COVID on public chest X-ray collections.\n"
        "- Later work showed many such models learn **shortcuts**: hospital markers, text, positioning, age."
    )

    st.subheader("Objectives")
    st.markdown(
        "1. Build a 4-class classifier (COVID, Lung_Opacity, Normal, Viral Pneumonia), comparing a baseline, a CNN from scratch and a pretrained DenseNet121.\n"
        "2. **Test with control models whether the classifier uses the lungs, or the source of the image.**"
    )

    c1, c2 = st.columns(2)
    c1.metric("Main model, test macro F1", "0.93")
    c2.metric("Model that never sees the lungs", "0.93")
    st.info("Key message: on this dataset a high score is not evidence of disease detection. Testing for shortcuts matters as much as the score.")


# ---------------------------------------------------------------- 2. Data
def data():
    st.header("Data: COVID-19 Radiography Database")
    st.markdown("21,165 PNG X-rays (299 × 299) with a lung mask each, assembled on Kaggle from several public collections. "
                "Each class has a metadata file, but it holds only the file name, format, size and source URL: "
                "no age, sex or patient ID.")

    counts = pd.DataFrame({"images": [10192, 6012, 3616, 1345],
                           "source collections": ["RSNA, Kermany (children)*", "RSNA", "six COVID collections", "Kermany (children)*"]},
                          index=["Normal", "Lung_Opacity", "COVID", "Viral Pneumonia"])
    c1, c2 = st.columns([1, 1.2])
    with c1:
        labels = [f"{n:,} ({n / counts['images'].sum():.0%})" for n in counts["images"]]
        fig = go.Figure(go.Bar(x=counts.index, y=counts["images"], marker_color=BLUE, text=labels, textposition="outside"))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), title="Images per class (7.6 : 1 imbalance)")
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.dataframe(counts.loc[["Viral Pneumonia", "Lung_Opacity", "Normal", "COVID"]], width="stretch")
        st.markdown("Lung_Opacity and Viral Pneumonia each have a Normal class from the same source as a control. "
                    "COVID has none, so it is the class where a model can most easily learn the source instead of the disease.")
        st.caption("\\* Kermany comes from a children's hospital (patients aged 1 to 5; Kermany et al., 2018). "
                   "Its images are easy to tell apart by eye: a child's body shape, with the chest filling more of the image, "
                   "and arms raised.")

    st.subheader("Finding 1: some source labels in the metadata are wrong")
    t1, t2 = st.tabs(["Normal: children labelled as RSNA", "COVID: Hannover images labelled as BIMCV"])
    with t1:
        st.image(core.asset("normal_boundaries.png"), width="stretch")
        st.caption("Normal-63 to 1403 are Kermany images (young children), but the metadata labels them RSNA (adults), "
                   "and the other way round for Normal-8852 to 10192.")
    with t2:
        st.image(core.asset("ml_workgroup_matches.png"), width="stretch")
        st.caption("I downloaded the original ML Workgroup repository (Hannover, 243 images) and matched it to the dataset: these images are incorrectly labelled BIMCV.")
    st.markdown("➜ I relabelled the Normal images and merged the six COVID collections into **'COVID sources (mixed)'**.")

    st.subheader("Finding 2: every source leaves visible marks")
    c1, c2 = st.columns(2)
    with c1:
        st.image(core.asset("group_samples.png"), width="stretch")
        st.caption("Average and random images per group. Kermany children: a child's body shape, the chest filling more of the image, arms raised.")
    with c2:
        st.image(core.asset("brightness_by_collection.png"), width="stretch")
        st.caption("Brightness outside the lungs differs by source; COVID images are the brightest there (a source cue).")

    st.subheader("Finding 3: 282 duplicates, 274 of them COVID")
    st.image(core.asset("near_duplicates.png"), width="stretch")
    st.caption("Left: the same X-ray re-cropped or with different contrast (COVID, r 0.97 to 0.99). Right: the closest pairs in the other classes are look-alikes, not copies. Removed before splitting: 20,883 images remain.")

    if core.data_available():
        with st.expander("Browse images by group"):
            splits = core.load_splits()
            group = st.selectbox("Group", core.GROUPS, key="browse_group")
            if st.button("Show other images", key="browse_btn"):
                st.session_state["browse_seed"] = st.session_state.get("browse_seed", 0) + 1
            sample = splits[splits["group"] == group].sample(6, random_state=st.session_state.get("browse_seed", 0))
            cols = st.columns(6)
            for col, (_, row) in zip(cols, sample.iterrows()):
                col.image(core.read_gray(row["path"]), caption=row["image_name"], width="stretch")


# ---------------------------------------------------------------- 3. Pre-processing
def preprocessing():
    st.header("Pre-processing")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown(
            "1. **Source labels corrected**: Normal relabelled; the six COVID collections merged into one group.\n"
            "2. **Duplicates removed before splitting**: 282 images; 20,883 remain.\n"
            "3. **Image regions**, all resized to 224 × 224 (the same DenseNet121 is trained on each):\n"
            "   - **box** (main input): a box cut around the lungs; keeps the heart, removes most border marks;\n"
            "   - **lungs only** (comparison): the box with everything outside the lungs black;\n"
            "   - **whole image** (comparison): the full X-ray, with all borders and marks;\n"
            "   - **no lungs** (control): the whole image with the lungs black;\n"
            "   - **no box** (control): the whole image with the box black.\n"
            "4. **Augmentation** (training only): rotation up to 5°, zoom out up to 5%, brightness ±0.1, black fill. "
            "No shift or zoom in (would cut off the lungs), no horizontal flip (heart side).\n"
            "5. **Split 70 / 15 / 15**, stratified by class **and** source group."
        )
    with c2:
        fig = go.Figure(go.Bar(x=["train", "validation", "test"], y=[14618, 3132, 3133], marker_color=[BLUE, GREY, ORANGE],
                               text=["14,618", "3,132", "3,133"], textposition="outside"))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), title="Split after duplicate removal")
        st.plotly_chart(fig, width="stretch")

    st.subheader("One X-ray, five inputs")
    if not core.data_available():
        st.image(core.asset("five_inputs_example.png"), width="stretch")
        st.caption("Example image (the dataset is not included in the repository)")
        return
    splits = core.load_splits()
    test = splits[splits["split"] == "test"]
    examples = test.groupby("group").sample(1, random_state=1)
    choice = st.selectbox("Example image", examples["image_name"] + "  (" + examples["group"] + ")", key="prep_choice")
    row = examples[examples["image_name"] == choice.split("  ")[0]].iloc[0]
    left, right = st.columns([1, 5], gap="large")
    with left:
        st.markdown("**Original**")
        st.image(core.read_gray(row["path"]), caption="299 × 299", width="stretch")
    with right:
        with st.container(border=True):
            st.markdown("**The five model inputs**")
            cols = st.columns(5)
            for col, (label, region) in zip(cols, [("box", "box"), ("lungs only", "lungs"), ("whole image", "whole"), ("no lungs", "no_lungs"), ("no box", "no_box")]):
                col.image(core.load_region(row["path"], row["mask_path"], region)[:, :, 0], clamp=True,
                          caption=f"{label}, 224 × 224", width="stretch")


# ---------------------------------------------------------------- 4. Modeling
def modeling():
    st.header("Modeling")
    st.markdown("Supervised classification, four classes. **Metric: macro F1.** Class weights in the loss and early stopping.")

    c1, c2 = st.columns([1.25, 1])
    with c1:
        v = R.VALIDATION.copy()
        fig = go.Figure(go.Bar(
            y=v["model"] + " · " + v["input"], x=v["validation macro F1"], orientation="h",
            marker_color=[ORANGE if "main" in m else BLUE for m in v["model"]],
            text=[f"{x:.2f}" for x in v["validation macro F1"]], textposition="outside"))
        fig.update_layout(height=500, margin=dict(l=10, r=40, t=40, b=10), title="Validation macro F1 of every model tried",
                          xaxis=dict(range=[0, 1.05]), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown(
            "- **Baselines**: majority class 0.16; logistic regression with class weights on 32 × 32 thumbnails: box 0.73, whole image 0.69, lungs only 0.65.\n"
            "- **Small CNN** from scratch: 4 conv blocks, 390k parameters, 0.89.\n"
            "- **DenseNet121, transfer learning**: pretrained on ImageNet, two phases: head (lr 1e-3), then all layers except batch norm (lr 1e-5): **0.93**.\n"
            "- Fine-tuning all layers mattered most: 0.79 head only → 0.87 last block → 0.93 all layers.\n"
            "- Run-to-run variation: the main model trained again with seeds 1 and 2 reaches 0.93 both times "
            "(SD 0.002); the other models were trained once."
        )

    st.subheader("Training curves")
    c1, c2 = st.columns([1, 3])
    with c1:
        label = st.radio("Model", list(core.HISTORIES), index=1, key="hist_model")
        metric = st.radio("Metric", ["macro F1", "loss", "accuracy"], key="hist_metric")
    with c2:
        history, phase2 = core.load_history(label)
        keys = {"macro F1": [("val_macro_f1", "validation")],
                "loss": [("loss", "training"), ("val_loss", "validation")],
                "accuracy": [("accuracy", "training"), ("val_accuracy", "validation")]}[metric]
        fig = go.Figure()
        for key, name in keys:
            y = history[key]
            epochs = list(range(1, len(y) + 1))
            if phase2:
                where = [f"epoch {e} (phase 2, epoch {e - phase2 + 1})" if e >= phase2 else f"epoch {e} (phase 1)" for e in epochs]
            else:
                where = [f"epoch {e}" for e in epochs]
            fig.add_trace(go.Scatter(x=epochs, y=y, mode="lines+markers", name=name, customdata=where,
                                     hovertemplate="%{y:.3f}<br>%{customdata}"))
        if phase2:
            fig.add_vline(x=phase2 - 0.5, line_dash="dot", line_color=GREY, annotation_text="phase 2: all layers")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=30), xaxis_title="epoch", yaxis_title=metric)
        st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------- 5. Results
def results():
    st.header("Results on the test set (3,133 images)")
    c1, _ = st.columns([1, 3])
    c1.metric("Main model macro F1", "0.93")

    c1, c2 = st.columns(2)
    with c1:
        metric = st.selectbox("Metric", list(R.TEST), index=1, key="res_metric")
        lo = 0.8 if metric != "mean ROC AUC" else 0.95
        st.plotly_chart(_ci_bar(R.test_table(metric), f"Test {metric}", highlight="DenseNet, box (main)", xrange=(lo, 1.0)),
                        width="stretch")
    with c2:
        p = R.PAIRED[R.PAIRED["metric"] == "macro F1"]
        fig = go.Figure(go.Scatter(
            x=p["difference"], y=p["comparison"], mode="markers", marker=dict(size=11, color=BLUE),
            error_x=dict(type="data", symmetric=False, array=p["high"] - p["difference"], arrayminus=p["difference"] - p["low"])))
        fig.add_vline(x=0, line_color=GREY)
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=30), title="Paired differences in macro F1 (same resamples)",
                          xaxis_title="difference, 95% CI", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

    st.markdown(
        "- Whole image beats the box by **0.026** [0.016, 0.036]: more of the image means more source cues.\n"
        "- Box and lungs only **cannot be distinguished** (+0.011 [−0.001, 0.023]).\n"
        "- The two controls are compared with the whole image on the next page."
    )

    st.markdown("Published work on this dataset: 93 to 97% accuracy. Whole-image model: 0.95 accuracy.")


# ---------------------------------------------------------------- 6. Interpretation
def interpretation():
    st.header("Interpretation: what do the models use?")
    st.markdown("The scores point one way: **the models rely heavily on the image source.**")

    st.subheader("1 · Errors follow the sources")
    errors = R.ERRORS_BY_GROUP.style.apply(
        lambda row: ["font-weight: bold" if row.name == "Total" and col not in ("images", "correct", "errors") else ""
                     for col in row.index], axis=1)
    st.dataframe(errors, width="stretch")
    st.caption("Main model (box), errors per true source group, validation set.")
    st.markdown("- Most errors stay within one source (**61%**) or fall between COVID and RSNA (**37%**); "
                "children and adults are almost never confused (**3%**).")

    st.subheader("2 · Controls without the lungs or the box")
    c1, c2, c3 = st.columns(3)
    c1.metric("Validation macro F1, whole image", "0.96")
    c2.metric("No lungs", "0.93")
    c3.metric("No box", "0.89")
    st.markdown(
        "- COVID and the two Kermany classes: **at most 3 points** lower recall without the lungs or the box.\n"
        "- **Only the RSNA pair** (same source) needed the lungs: without the box, recall fell from 90% to 82% "
        "(Lung_Opacity) and from 97% to 84% (Normal)."
    )

    st.subheader("3 · Grad-CAM: average heatmap per group (validation)")
    t1, t2 = st.tabs(["Box, lungs only, whole image", "Controls: no lungs, no box"])
    with t1:
        st.image(core.asset("gradcam_regions_avg.png"), width="stretch",
                 caption="Cyan = where the box lies in at least half of the images. The patient's right is on the left.")
    with t2:
        st.image(core.asset("gradcam_controls_avg.png"), width="stretch",
                 caption="White = blacked-out lungs, cyan = box.")
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        st.markdown("**On the same image, two models agree only weakly** (0.27 and 0.32, against 0.11 and 0.13 "
                    "for a random image). Grad-CAM shows where the models look, not why.")
        agreement = R.GRADCAM_AGREEMENT.style.format("{:.2f}").apply(
            lambda row: ["font-weight: bold" if row.name == "All images" else "" for _ in row],
            axis=1)
        st.dataframe(agreement, width="stretch")
        st.caption("Median Spearman correlation of the 7 × 7 maps, images where both models predict the same class.")

    st.success("Conclusion of the analysis: the scores are stable, but they are not evidence that the models detect lung disease.")


# ---------------------------------------------------------------- 7. Demo
def demo():
    missing = [f for f, _ in core.DEMO_MODELS.values() if not (core.MODELS_DIR / f).exists()]
    if missing or not core.data_available():
        st.header("Demo: prediction and Grad-CAM")
        st.markdown("One **test** image per class, with the prediction of the main model (box) and Grad-CAM, which shows "
                    "where the model looked for its predicted class.")
        st.image(core.asset("demo_example.png"), width="stretch")
        st.caption("Example output of the demo (the models are not included in the repository). "
                   "Orange bar = true class. White outline = lungs.")
        return

    st.header("Demo: same X-ray, different inputs")
    st.markdown("Pick a **test** image (never used in training or model choice). Each model predicts live, and Grad-CAM shows "
                "where it looked for its predicted class. Nothing is retrained.")
    test = core.load_splits()
    test = test[test["split"] == "test"]

    c1, c2, c3 = st.columns([1.3, 1, 1.6])
    group = c1.selectbox("Source group", ["any"] + core.GROUPS, key="demo_group")
    pool = test if group == "any" else test[test["group"] == group]
    options = sorted(pool["image_name"])
    if st.session_state.get("demo_name") not in options:
        st.session_state["demo_name"] = pool.sample(1, random_state=0)["image_name"].iloc[0]
    if c2.button("🎲 Random test image", width="stretch"):
        st.session_state["demo_name"] = pool.sample(1)["image_name"].iloc[0]
    chosen = c3.selectbox("or choose by name", options, key="demo_name")
    models = st.multiselect("Models", list(core.DEMO_MODELS), default=["Box (main model)", "Whole image", "No lungs (control)"],
                            key="demo_models")

    row = test[test["image_name"] == chosen].iloc[0]
    left, right = st.columns([1, 3.2])
    with left:
        st.image(core.read_gray(row["path"]), width="stretch")
        st.markdown(f"**True class:** {row['class']}  \n**Source group:** {row['group']}  \n`{row['image_name']}`")

    with right:
        if not models:
            st.info("Select at least one model.")
            return
        cols = st.columns(len(models))
        for col, label in zip(cols, models):
            region = core.DEMO_MODELS[label][1]
            with col:
                with st.spinner(f"{label} ..."):
                    probs, image, cam = core.predict_with_gradcam(label, row["path"], row["mask_path"])
                lungs, box = core.lung_mask_in_input(row["path"], row["mask_path"], region)
                pred = core.CLASS_NAMES[int(np.argmax(probs))]
                ok = pred == row["class"]
                st.markdown(f"**{label}**  \n{'✅' if ok else '❌'} {pred} ({probs.max():.0%})")
                fig = core.overlay_figure(image, cam, lungs, box)
                st.pyplot(fig, width="stretch")
                plt.close(fig)
                share = float((cam * lungs).sum() / (cam.sum() + 1e-8))
                st.caption(f"heat in lungs {share:.0%} · lung area {lungs.mean():.0%}")
                fig = go.Figure(go.Bar(x=probs, y=core.CLASS_NAMES, orientation="h",
                                       marker_color=[ORANGE if c == row["class"] else BLUE for c in core.CLASS_NAMES]))
                fig.update_layout(height=170, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(range=[0, 1], tickformat=".0%"),
                                  yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, width="stretch", key=f"probs_{label}")
    st.caption("Orange bar = true class. White outline = lungs, cyan = box. For the no-lungs model the lungs are black, "
               "for the no-box model the whole box: whatever they predict comes from outside these areas.")


# ---------------------------------------------------------------- 8. Conclusion
def conclusion():
    st.header("Conclusion")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("What I showed")
        st.markdown(
            "- A DenseNet121 reaches **0.93 macro F1** on a held-out test set.\n"
            "- On the whole image, as in most published work, it reaches 0.95 macro F1 and 0.95 accuracy, "
            "in the range of published results (93 to 97% accuracy).\n"
            "- But models without the lungs or without the box still reach **0.93** and **0.89** (validation; whole image 0.96): "
            "the classes are separable by source, age and markers.\n"
            "- The dataset has **wrong source labels** and **duplicate images**. Neither is mentioned on Kaggle, "
            "and none of the published studies I reviewed corrects them."
        )
        st.subheader("Limitations")
        st.markdown(
            "- Class and source are mixed up in this dataset for COVID, which has no Normal class from its own sources.\n"
            "- The wrong source labels made a leave-one-source-out analysis of the COVID images impossible. "
            "Studies using this metadata should check it first.\n"
            "- No patient IDs: X-rays of one patient may be in both training and test.\n"
            "- Limited time and GPU."
        )
    with c2:
        st.subheader("Future work")
        st.markdown(
            "- Training: weight decay (AdamW) to narrow the gap between training and validation loss; "
            "k-fold cross-validation to measure how much the scores vary between splits.\n"
            "- Test on a collection where COVID and the other classes come from the same hospital.\n"
            "- Report the metadata errors to the dataset maintainers."
        )

    st.info("**Main message:** a high score on a public chest X-ray collection can be misleading. Unless the data, the sources "
            "and the model's behaviour are checked from several angles, it does not show that a model detects the disease.")

    with st.expander("Compared with published work"):
        literature = R.LITERATURE.style.apply(
            lambda row: ["font-weight: bold" if row["Data (images)"].startswith("this dataset") else "" for _ in row],
            axis=1)
        st.dataframe(literature, width="stretch", hide_index=True)
        st.caption("Published studies on this dataset report 93 to 97% accuracy, without removing duplicates or controlling for source. "
                   "Studies that hold out sources report much lower scores (Tartaglione 2020, Ahmed 2021, Dhont 2022).")
