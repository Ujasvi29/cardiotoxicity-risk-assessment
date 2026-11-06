"""Page 2: Dataset & Cohort Analysis.

Comprehensive inspection of raw and processed clinical, functional waveform,
and TDI Doppler echocardiogram datasets with robust, individual CSV parsing.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from app_components.header import render_header, render_integrity_banner
from app_components.metrics_cards import render_metric_card
from app_components.visualizers import plot_class_distribution, plot_waveforms


def safe_load_csv(path: Path, sep: str = ",", decimal: str = ".", description: str = "") -> pd.DataFrame | None:
    """Load a CSV file with explicit delimiter/decimal configuration and graceful error handling."""
    if not path.exists():
        st.warning(f"File not found: {path} ({description})")
        return None
    try:
        return pd.read_csv(path, sep=sep, decimal=decimal)
    except Exception as exc:
        st.error(f"Failed to load {path.name} ({description}): {exc}")
        return None


@st.cache_data
def load_all_datasets():
    """Load all cohort datasets individually with their true delimiters and decimal conventions."""
    dataset_dir = Path("dataset")
    mapping_dir = Path("data/processed/mapping")

    # Raw files use European semicolon delimiter and comma decimal convention
    df_clin = safe_load_csv(
        dataset_dir / "BC_cardiotox_clinical_variables.csv",
        sep=";", decimal=",", description="Raw Clinical Dataset"
    )
    df_func = safe_load_csv(
        dataset_dir / "BC_cardiotox_functional_variable.csv",
        sep=";", decimal=",", description="Raw Functional Waveforms"
    )
    df_comb = safe_load_csv(
        dataset_dir / "BC_cardiotox_clinical_and_functional_variables.csv",
        sep=";", decimal=",", description="Combined Raw Clinical & Functional Dataset"
    )

    # Processed mapping audit files use standard comma delimiter and dot decimal convention
    df_mod = safe_load_csv(
        mapping_dir / "modality_availability_summary.csv",
        sep=",", decimal=".", description="Modality Availability Audit"
    )
    df_audit = safe_load_csv(
        mapping_dir / "record_linkage_audit.csv",
        sep=",", decimal=".", description="Record Linkage Audit"
    )
    df_unres = safe_load_csv(
        mapping_dir / "unresolved_mappings.csv",
        sep=",", decimal=".", description="Unresolved Mapping Registry"
    )

    return {
        "clinical": df_clin,
        "functional": df_func,
        "combined": df_comb,
        "modality_summary": df_mod,
        "audit": df_audit,
        "unresolved": df_unres,
    }


def render():
    render_header(
        title="Dataset & Cohort Analysis",
        subtitle="Exploratory Analysis of Clinical Cohorts, Discretized Functional Waveforms, Doppler Images, and Linkage Provenance",
        category="Data Architecture",
    )
    render_integrity_banner()

    data_store = load_all_datasets()
    df_clin = data_store["clinical"]
    df_func = data_store["functional"]
    df_comb = data_store["combined"]
    df_mod = data_store["modality_summary"]
    df_audit = data_store["audit"]
    df_unres = data_store["unresolved"]

    tabs = st.tabs([
        "Clinical Cohort (N=531)",
        "Functional Waveforms (N=270)",
        "TDI Doppler Images (270)",
        "Class Distributions",
        "Modality Linkage Audit",
    ])

    # TAB 1: Clinical Dataset
    with tabs[0]:
        st.subheader("Baseline Clinical Features (Cohort A, N=531)")
        st.markdown(
            "The clinical cohort comprises **531 breast cancer patients** receiving cardiotoxic chemotherapy. "
            "It records 27 clinical parameters including anthropometrics, baseline echocardiography (LVEF, wall thickness, diameters), "
            "prior cardiovascular comorbidities, and specific chemotherapeutic regimens."
        )
        if df_clin is not None:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_card("Total Patients", f"{len(df_clin):,}", "Cohort A (Clinical)")
            with c2:
                render_metric_card("Clinical Variables", f"{df_clin.shape[1]}", "25 Features + Target/Time")
            with c3:
                ctrcd_pos = int((df_clin["CTRCD"] == 1).sum())
                render_metric_card("CTRCD Positive", f"{ctrcd_pos}", f"{(ctrcd_pos/len(df_clin)):.2%} Prevalence")
            with c4:
                render_metric_card("Median Follow-up", f"{df_clin['time'].median():.0f} days", "Range: 1–1,825 days")

            st.markdown("#### Patient Clinical Feature Table Preview")
            st.dataframe(df_clin.head(15), use_container_width=True)

            with st.expander("Clinical Feature Definitions, Categories & Measurement Units"):
                st.markdown(
                    """
                    | Feature | Full Clinical Name | Category | Significance / Measurement |
                    | :--- | :--- | :--- | :--- |
                    | **age** | Patient Age | Continuous | Recorded in years at treatment baseline |
                    | **weight**, **height** | Anthropometrics | Continuous | kg and cm (used for Body Surface Area calculation) |
                    | **LVEF** | Left Ventricular Ejection Fraction | Continuous | Primary systolic function indicator (%) |
                    | **heart_rate**, **heart_rhythm** | Vital Sign & ECG | Continuous/Binary | Beats per min; Sinus rhythm (0) vs Atrial fibrillation (1) |
                    | **PWT** | Posterior Wall Thickness | Continuous | Left ventricular posterior wall thickness in cm |
                    | **LAd**, **LVDd**, **LVSd** | Chamber Dimensions | Continuous | Left atrial, diastolic, and systolic chamber diameters (cm) |
                    | **AC**, **antiHER2** | Chemotherapy Regimens | Binary | Anthracycline or anti-HER2 targeted therapy (0=No, 1=Yes) |
                    | **HTA**, **DL**, **DM**, **smoker** | Cardiovascular Risk Factors | Binary | Hypertension, Dyslipidemia, Diabetes Mellitus, Smoking |
                    | **RTprev**, **CIprev**, **ARRprev** | Prior Cardiac Comorbidities | Binary | Prior Radiotherapy, Cardiac Insufficiency, Arrhythmias |
                    | **CTRCD** | Cardiotoxicity Outcome | Binary Target | **1 = Experienced CTRCD**, 0 = Event-free |
                    | **time** | Follow-up Duration | Clinical Metadata | Days from chemotherapy initiation to event or censorship |
                    """
                )
        else:
            st.error("Clinical dataset could not be loaded. Please ensure dataset/BC_cardiotox_clinical_variables.csv exists.")

    # TAB 2: Functional Waveforms
    with tabs[1]:
        st.subheader("Discretized Tissue Doppler Waveforms (Cohort B, N=270)")
        st.markdown(
            "For **270 patients**, myocardial tissue velocity cycles were captured using Tissue Doppler Imaging (TDI). "
            "Each continuous velocity tracing was normalized over the cardiac cycle and discretized into **1,001 equidistant coordinates** ($t_1 \\dots t_{1001}$) "
            "representing longitudinal myocardial velocity in cm/s."
        )
        if df_func is not None:
            c1, c2, c3 = st.columns(3)
            with c1:
                render_metric_card("Waveform Records", f"{len(df_func)}", "Cohort B Patients")
            with c2:
                render_metric_card("Discretized Coordinates", "1,001 Points", "Normalized Interval [0, 1]")
            with c3:
                pos_b = int((df_func["CTRCD"] == 1).sum())
                render_metric_card("Cohort B CTRCD Events", f"{pos_b}", f"{(pos_b/len(df_func)):.2%} Prevalence")

            st.markdown("#### Interactive Waveform Visualization")
            wf_cols = [c for c in df_func.columns if c.startswith("t ")]
            wf_array = df_func[wf_cols].to_numpy(dtype=np.float32)

            col_select, col_plot = st.columns([1, 2.5])
            with col_select:
                st.markdown("**Select Sample Records:**")
                sample_indices = st.multiselect(
                    "Waveform Rows to Overlay:",
                    options=list(range(len(df_func))),
                    default=[0, 1, 2, 3],
                    max_selections=6,
                )
                if sample_indices:
                    st.caption("Selected patient target outcomes:")
                    for idx in sample_indices:
                        target = int(df_func.iloc[idx]["CTRCD"])
                        status_str = "CTRCD Positive (1)" if target == 1 else "Event-Free (0)"
                        st.write(f"- Patient Row {idx}: **{status_str}**")

            with col_plot:
                if sample_indices:
                    selected_wfs = wf_array[sample_indices]
                    labels = [f"Row {idx} (CTRCD={int(df_func.iloc[idx]['CTRCD'])})" for idx in sample_indices]
                    fig = plot_waveforms(selected_wfs, labels, title=f"TDI Velocity Cycles (Patient Rows {sample_indices})")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("Select at least one patient row from the list to render waveforms.")
        else:
            st.error("Functional waveform dataset could not be loaded.")

    # TAB 3: TDI Images
    with tabs[2]:
        st.subheader("Tissue Doppler Imaging (TDI) Spectral Echocardiograms")
        st.markdown(
            "The dataset archive includes **270 Doppler echocardiogram images** in `dataset/IMAGES`. "
            "These echocardiograms display spectral Doppler velocity envelopes where the vertical deflection represents longitudinal myocardial velocity."
        )
        image_dir = Path("dataset/IMAGES")
        if image_dir.exists():
            image_files = sorted(list(image_dir.glob("*.png")), key=lambda p: p.name)
            st.success(f"Located {len(image_files)} PNG Doppler images in `dataset/IMAGES`.")

            col_ctrl1, col_ctrl2 = st.columns([2, 1])
            with col_ctrl1:
                selected_idx = st.slider("Select Doppler Image Index (0 to 269):", 0, len(image_files) - 1, 0)
            with col_ctrl2:
                st.write("")
                st.write("")
                selected_img_path = image_files[selected_idx]
                st.caption(f"File: `{selected_img_path.name}`")

            try:
                pil_img = Image.open(selected_img_path)
                col_img, col_info = st.columns([1.5, 1.0])
                with col_img:
                    st.image(pil_img, caption=f"TDI Doppler Echocardiogram: {selected_img_path.name}", use_container_width=True)
                with col_info:
                    st.markdown("#### Image Technical Attributes")
                    st.markdown(
                        f"""
                        - **Filename:** `{selected_img_path.name}`
                        - **Native Resolution:** {pil_img.size[0]} $\\times$ {pil_img.size[1]} px
                        - **Color Encoding:** {pil_img.mode} (RGB)
                        - **Spectral Tracing:** Lower coordinate box ($-20$ to $+20$ cm/s)
                        - **Preprocessing Target:** $224 \\times 224$ px for EfficientNet-B0
                        """
                    )
                    st.warning(
                        "Linkage Status: Unverified. Image filenames are sequential technical identifiers without a published patient cross-reference table."
                    )
            except Exception as exc:
                st.error(f"Error loading image: {exc}")
        else:
            st.error("dataset/IMAGES directory not found.")

    # TAB 4: Class Distributions
    with tabs[3]:
        st.subheader("CTRCD Class Distribution & Imbalance Analysis")
        st.markdown(
            "In cardio-oncology cohorts, cardiotoxicity is an acute, minority event. "
            "Standard classification models trained without class imbalance compensation will optimize purely for the majority class."
        )
        if df_clin is not None:
            c_pos = int((df_clin["CTRCD"] == 1).sum())
            c_neg = int((df_clin["CTRCD"] == 0).sum())

            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                fig_dist = plot_class_distribution({"0": c_neg, "1": c_pos}, title="Cohort A Class Balance (N=531)")
                st.pyplot(fig_dist)
                plt.close(fig_dist)
            with c2:
                st.markdown("#### Empirical Imbalance Rates")
                render_metric_card("Event-Free (Class 0)", f"{c_neg:,}", f"{(c_neg/531):.2%} of Cohort A")
                render_metric_card("CTRCD Positive (Class 1)", f"{c_pos:,}", f"{(c_pos/531):.2%} of Cohort A")
                st.markdown(
                    """
                    **Key Clinical Implication:**  
                    A baseline 'majority class classifier' predicting no toxicity for every patient achieves **89.8% accuracy**, 
                    yet misses **100% of CTRCD cases** (0% Sensitivity). 
                    Therefore, performance must be evaluated using **Sensitivity, Specificity, Balanced Accuracy, and PR-AUC**.
                    """
                )

    # TAB 5: Linkage Audit
    with tabs[4]:
        st.subheader("Data Linkage & Multi-Modal Provenance Audit")
        st.markdown(
            "The data governance framework includes a complete record linkage audit in `data/processed/mapping/`. "
            "This table documents the exact availability and verified alignment of all modalities across the dataset."
        )

        if df_mod is not None:
            st.markdown("#### 1. Modality Availability Summary")
            st.dataframe(df_mod, use_container_width=True, hide_index=True)

        if df_unres is not None:
            st.markdown("#### 2. Open Provenance Limitations & Resolutions")
            st.dataframe(df_unres, use_container_width=True, hide_index=True)

        if df_audit is not None:
            st.markdown("#### 3. Record Linkage Audit (Sample of 531 Records)")
            display_cols = [
                "technical_record_key", "source_combined_row", "clinical_record_available",
                "functional_waveform_available", "image_available", "CTRCD",
                "clinical_functional_link_status", "functional_image_link_status"
            ]
            valid_cols = [c for c in display_cols if c in df_audit.columns]
            st.dataframe(df_audit[valid_cols].head(25), use_container_width=True, hide_index=True)

