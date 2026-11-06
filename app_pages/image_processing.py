"""Page 4: Doppler Image Processing & Spectral Extraction.

Analysis of Tissue Doppler Imaging (TDI) echocardiograms, velocity envelope physics,
region-of-interest (ROI) detection, and tensor normalization.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

from app_components.header import render_header, render_integrity_banner, render_tech_badge
from app_components.metrics_cards import render_metric_card
from src.data.image_features import load_image_tensor
from src.data.image_preprocessing import get_doppler_roi_bounds


def render():
    render_header(
        title="Doppler Image Processing & Spectral Extraction",
        subtitle="Spectral Doppler Myocardial Velocity Tracings, Region-of-Interest (ROI) Cropping, and Tensor Standardization",
        category="Image Processing Pipeline",
    )
    render_integrity_banner()

    image_dir = Path("dataset/IMAGES")
    if not image_dir.exists():
        st.error("dataset/IMAGES directory not found.")
        return

    image_files = sorted(list(image_dir.glob("*.png")), key=lambda p: p.name)
    if not image_files:
        st.error("No PNG images found in dataset/IMAGES.")
        return

    # Section 1: Clinical Doppler Echocardiography Context
    st.subheader("1. Clinical Biophysics of Tissue Doppler Imaging (TDI)")
    st.markdown(
        """
        **Tissue Doppler Imaging (TDI)** captures longitudinal velocity shifts of the mitral annulus. 
        Unlike standard B-mode ultrasound that depicts cardiac anatomy, TDI displays a continuous spectral velocity curve over time:
        - **Systolic Wave ($s'$):** Positive upward deflection reflecting peak longitudinal myocardial contraction velocity.
        - **Early Diastolic Wave ($e'$):** Negative downward deflection reflecting active ventricular relaxation (diastolic recoil).
        - **Late Diastolic Wave ($a'$):** Negative deflection corresponding to atrial contraction.
        
        Subclinical anthracycline cardiotoxicity manifests as early reductions in peak $s'$ and $e'$ velocities **well before global LVEF decline occurs**.
        """
    )

    st.markdown("---")

    # Section 2: Interactive Doppler ROI Inspection
    st.subheader("2. Interactive Doppler Spectral ROI Preprocessor")
    st.markdown(
        "Raw echocardiograms contain ultrasound machine metadata, manufacturer watermarks, telemetry ECG leads, and gain scales. "
        "The automated ROI preprocessor isolates the active Doppler spectral box before feeding the image to the deep learning encoder."
    )

    c_sel1, c_sel2 = st.columns([1.5, 1.5])
    with c_sel1:
        selected_img_name = st.selectbox(
            "Select Doppler Echocardiogram to Inspect:",
            options=[p.name for p in image_files],
            index=0,
        )
        selected_img_path = image_dir / selected_img_name

    with c_sel2:
        apply_crop = st.checkbox("Enable Automated Spectral Doppler ROI Crop", value=True)
        st.caption("When enabled, extracts the calibrated lower velocity rectangle and discards peripheral UI overlays.")

    # Image processing comparison
    col_raw, col_proc = st.columns(2)

    with col_raw:
        st.markdown("#### Raw Acquired Echocardiogram")
        raw_pil = Image.open(selected_img_path)
        st.image(raw_pil, caption=f"Original File: {selected_img_name} ({raw_pil.size[0]}x{raw_pil.size[1]} px)", use_container_width=True)

    with col_proc:
        st.markdown("#### Preprocessed Input Tensor (224x224 RGB)")
        try:
            tensor = load_image_tensor(selected_img_path, crop_roi=apply_crop, image_size=224)
            unnorm_np = tensor.numpy().transpose(1, 2, 0)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            display_img = np.clip((unnorm_np * std + mean) * 255.0, 0, 255).astype(np.uint8)
            st.image(display_img, caption=f"Transformed Model Input ({'Spectral ROI' if apply_crop else 'Full Resize'})", use_container_width=True)
        except Exception as exc:
            st.error(f"Preprocessing error: {exc}")
            return

    # Metrics on processed tensor
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Input Tensor Shape", f"{list(tensor.shape)}", "Rank-3 [C, H, W]")
    with m2:
        render_metric_card("Normalized Channels", "3 RGB Channels", "Standard PyTorch Format")
    with m3:
        render_metric_card("Spatial Dimensions", "224 x 224 px", "Target Resolution")
    with m4:
        render_metric_card("Normalization Scheme", "ImageNet Stats", "Zero-Mean Unit-Variance")

    st.markdown("---")

    # Section 3: ROI Bounding Coordinates
    st.subheader("3. Calibrated Bounding Box Coordinates")
    bounds = get_doppler_roi_bounds()
    st.markdown(
        f"""
        The spectral bounding box is calibrated to isolate the velocity spectrum based on the original clinical acquisition protocol:
        - **Vertical Doppler Window ($Y$):** Row `{bounds.get('roi_y_min')}` to Row `{bounds.get('roi_y_max')}` (Height: `{bounds.get('roi_height')}` px). Masks telemetry ECG, machine branding, and status legends.
        - **Full Width Window ($X$):** Spans `{bounds.get('roi_width')}` pixels across the temporal cardiac cycle.
        - **Zero-Velocity Baseline:** Calibrated at row `{bounds.get('baseline_zero_velocity_y')}`.
        - **Physical Velocity Resolution:** `{bounds.get('cm_per_second_per_pixel', 0):.4f}` cm/s per vertical pixel.
        """
    )

