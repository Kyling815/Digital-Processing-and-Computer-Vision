from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.processing.scanner import DocumentScanner
from src.utils.image_io import read_image


st.set_page_config(page_title="Classical Document Scanner", layout="wide")
st.title("Automatic Document Scanner — Classical Computer Vision")
source = st.radio("Input", ["Upload JPEG/PNG", "Processed dataset"])
image = None
label = ""
if source == "Upload JPEG/PNG":
    uploaded = st.file_uploader("Document image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR); label = uploaded.name
else:
    choices = sorted(Path("data/processed").glob("*/images/*.*"))
    if choices:
        selected = st.selectbox("Image", choices, format_func=str)
        image = read_image(selected); label = str(selected)
    else:
        st.info("Run scripts/prepare_dataset.py first.")

detector_name = st.selectbox("Detector", ["baseline", "improved"])
method = st.selectbox("Baseline boundary mode", ["canny", "threshold"])
debug = st.checkbox("Show intermediate stages", value=True)
if image is not None and st.button("Scan", type="primary"):
    scanner = DocumentScanner("configs/default.yaml")
    result = scanner.scan(image, method, detector=detector_name)
    st.caption(label)
    if not result.success:
        st.error(f"{result.reason_code}: {result.message}")
    else:
        st.success(f"Detected in {result.processing_time_ms:.1f} ms")
        columns = st.columns(3)
        columns[0].image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original")
        columns[1].image(cv2.cvtColor(result.corrected_image, cv2.COLOR_BGR2RGB), caption="Color scan")
        columns[2].image(result.binary_image, caption="Black-and-white scan", clamp=True)
        encoded = cv2.imencode(".png", result.binary_image)[1].tobytes()
        st.download_button("Download scan", encoded, "document_scan.png", "image/png")
        if detector_name == "improved":
            baseline = scanner.scan(image, method, detector="baseline")
            st.subheader("Baseline vs improved")
            compare = st.columns(2)
            if baseline.success:
                compare[0].image(cv2.cvtColor(baseline.corrected_image, cv2.COLOR_BGR2RGB), caption="Baseline corrected")
            else:
                compare[0].warning(f"Baseline: {baseline.reason_code}")
            compare[1].image(cv2.cvtColor(result.corrected_image, cv2.COLOR_BGR2RGB),
                             caption=f"Improved corrected ({result.detection_method})")
    if debug and result.debug_images:
        st.subheader("Processing stages")
        for name, value in result.debug_images.items():
            display = cv2.cvtColor(value, cv2.COLOR_BGR2RGB) if value.ndim == 3 else value
            st.image(display, caption=name, clamp=True)
    with st.expander("Result metadata"):
        st.json({"success": result.success, "reason_code": result.reason_code,
                 "corners": result.corners.tolist() if result.corners is not None else None,
                 "processing_time_ms": result.processing_time_ms})

