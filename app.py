from __future__ import annotations

import json
import hashlib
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
        upload_bytes = uploaded.getvalue()
        image = cv2.imdecode(np.frombuffer(upload_bytes, np.uint8), cv2.IMREAD_COLOR); label = uploaded.name
        image_key = hashlib.sha256(upload_bytes).hexdigest()
else:
    choices = sorted(Path("data/processed").glob("*/images/*.*"))
    if choices:
        selected = st.selectbox("Image", choices, format_func=str)
        image = read_image(selected); label = str(selected)
        image_key = (label, selected.stat().st_mtime_ns)
    else:
        st.info("Run scripts/prepare_dataset.py first.")

algorithm = st.selectbox("Algorithm", ["A7", "A0", "A8-R", "A8-Q", "A9-D", "A9-S", "A9-E"])
detector_name = "improved"
method = st.selectbox("Baseline boundary mode", ["canny", "threshold"])
debug = st.checkbox("Show intermediate stages", value=True)
if image is not None and st.button("Scan", type="primary"):
    config_path = ("configs/final_a9.yaml" if algorithm.startswith("A9") else
                   "configs/final_a8.yaml" if algorithm.startswith("A8") else "configs/frozen_a7.yaml")
    scanner = DocumentScanner(config_path)
    result = scanner.scan(image, method, detector=detector_name, variant=algorithm)
    st.session_state["scan_result"] = result
    st.session_state["scan_label"] = label
    st.session_state["scan_input_key"] = (image_key, algorithm, method)
if image is not None and "scan_result" in st.session_state and st.session_state.get("scan_input_key") == (image_key, algorithm, method):
    result = st.session_state["scan_result"]
    label = st.session_state.get("scan_label", label)
    st.caption(label)
    if not result.success:
        if result.reason_code == "REVIEW_REQUIRED":
            st.warning("Review required: document evidence is insufficient for an automatic scan.")
        else:
            st.error(f"{result.reason_code}: {result.message}")
    else:
        st.success(f"Detected in {result.processing_time_ms:.1f} ms")
        columns = st.columns(4)
        columns[0].image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original")
        columns[1].image(cv2.cvtColor(result.corrected_image, cv2.COLOR_BGR2RGB), caption="Color scan")
        columns[2].image(result.binary_image, caption="Black-and-white scan", clamp=True)
        columns[3].image(result.grayscale_image, caption="Grayscale scan", clamp=True)
        encoded = cv2.imencode(".png", result.binary_image)[1].tobytes()
        st.download_button("Download scan", encoded, "document_scan.png", "image/png")
        if algorithm != "A0":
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
                 "processing_time_ms": result.processing_time_ms,
                 "detection_method": result.detection_method,
                 "boundary_quality": result.confidence if algorithm.startswith(("A8","A9")) else None,
                 "document_evidence": result.diagnostics.get("document_score") if algorithm.startswith("A9") else None,
                 "legacy_confidence": result.confidence if algorithm in {"A0","A7"} else None,
                 "decision": result.diagnostics.get("decision", "ACCEPT" if result.success else "REJECT"),
                 "candidate_count": result.candidate_count,
                 "recovery_stages": result.diagnostics.get("recovery_stages", result.diagnostics.get("stages")),
                 "selected_candidate": result.diagnostics.get("selected_candidate"),
                 "stage_runtimes_ms": result.stage_runtimes_ms, "output_quality": result.output_quality})

