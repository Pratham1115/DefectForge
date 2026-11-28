"""
Model Evaluation Page — DefectForge
Displays and compares baseline (real-only) vs augmented (real+synthetic) model performance.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation import DetectionMetrics, compare_experiments
from src.utils.logger import get_logger

logger = get_logger(__name__)

EVAL_DIR   = Path("outputs/evaluation")
BASELINE   = EVAL_DIR / "baseline_metrics.json"
AUGMENTED  = EVAL_DIR / "augmented_metrics.json"
COMPARISON = EVAL_DIR / "comparison_report.json"


def render() -> None:
    st.title("📊 Model Evaluation")
    st.markdown("Compare defect detection performance: **Real-Only** vs **Real + Synthetic** data.")
    st.markdown("---")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("🔵 Baseline (Real Only)")
        baseline_data = _load_metrics(BASELINE)
        if baseline_data:
            _metrics_card(baseline_data)
        else:
            st.info("No baseline results yet. Train the model on real data first.")
            _demo_card("Baseline", example_auroc=0.812, example_f1=0.745)

    with col_right:
        st.subheader("🟢 Augmented (Real + Synthetic)")
        augmented_data = _load_metrics(AUGMENTED)
        if augmented_data:
            _metrics_card(augmented_data)
        else:
            st.info("No augmented results yet. Train with synthetic data first.")
            _demo_card("Augmented", example_auroc=0.891, example_f1=0.823)

    st.markdown("---")

    # --- Comparison report ---
    st.subheader("📈 Comparison Report")

    if baseline_data and augmented_data:
        _real_comparison(baseline_data, augmented_data)
    else:
        _demo_comparison()

    st.markdown("---")

    # --- Per-metric bar chart ---
    st.subheader("📉 Metric Overview Chart")
    _metric_chart(baseline_data, augmented_data)

    # --- Export ---
    _export_section()


# ------------------------------------------------------------------
# Component helpers
# ------------------------------------------------------------------

def _metrics_card(data: dict) -> None:
    st.metric("Accuracy",    f"{data.get('accuracy',    0):.4f}")
    st.metric("Precision",   f"{data.get('precision',   0):.4f}")
    st.metric("Recall",      f"{data.get('recall',      0):.4f}")
    st.metric("F1-Score",    f"{data.get('f1',          0):.4f}")
    st.metric("Image AUROC", f"{data.get('image_auroc', 0):.4f}")
    st.metric("Pixel AUROC", f"{data.get('pixel_auroc', 0):.4f}")
    st.metric("IoU",         f"{data.get('iou',         0):.4f}")


def _demo_card(label: str, example_auroc: float, example_f1: float) -> None:
    st.markdown(f"*(Demo values for illustration — {label})*")
    st.metric("Image AUROC (demo)", f"{example_auroc:.4f}")
    st.metric("F1-Score (demo)",    f"{example_f1:.4f}")


def _real_comparison(baseline: dict, augmented: dict) -> None:
    metric_keys = ["accuracy", "precision", "recall", "f1", "image_auroc", "pixel_auroc"]
    cols        = st.columns(len(metric_keys))
    for col, key in zip(cols, metric_keys):
        b_val  = baseline.get(key, 0)
        a_val  = augmented.get(key, 0)
        delta  = a_val - b_val
        label  = key.replace("_", " ").title()
        col.metric(label, f"{a_val:.4f}", delta=f"{delta:+.4f}")


def _demo_comparison() -> None:
    st.markdown("*(Showing demo comparison — run both experiments to see real results.)*")
    demo = {
        "Metric":           ["Accuracy", "Precision", "Recall", "F1", "Image AUROC"],
        "Baseline (Demo)":  [0.812, 0.788, 0.761, 0.745, 0.812],
        "Augmented (Demo)": [0.871, 0.856, 0.839, 0.823, 0.891],
        "Δ":                ["+5.9%", "+6.8%", "+7.8%", "+7.8%", "+7.9%"],
    }
    st.table(demo)
    st.caption(
        "These are illustrative values. Actual results depend on dataset size, "
        "quality of synthetic images and training configuration."
    )


def _metric_chart(baseline: dict | None, augmented: dict | None) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        st.info("Install plotly for interactive charts: `pip install plotly`")
        return

    metric_keys   = ["accuracy", "precision", "recall", "f1", "image_auroc", "pixel_auroc"]
    labels        = [k.replace("_", " ").title() for k in metric_keys]

    b_vals = [baseline.get(k,  0.0) if baseline  else _demo_b(k) for k in metric_keys]
    a_vals = [augmented.get(k, 0.0) if augmented else _demo_a(k) for k in metric_keys]

    fig = go.Figure(data=[
        go.Bar(name="Baseline (Real Only)",     x=labels, y=b_vals, marker_color="#4C72B0"),
        go.Bar(name="Augmented (Real+Synth)",   x=labels, y=a_vals, marker_color="#55A868"),
    ])
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 1.05], title="Score"),
        title="Model Performance Comparison",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)


def _export_section() -> None:
    st.subheader("📥 Export Results")
    comp = _load_metrics(COMPARISON)
    if comp:
        st.download_button(
            "⬇️ Download Comparison Report (JSON)",
            data=json.dumps(comp, indent=2),
            file_name="comparison_report.json",
            mime="application/json",
        )
    else:
        st.info("No comparison report found yet. Run both experiments first.")


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _load_metrics(path: Path) -> dict | None:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def _demo_b(key: str) -> float:
    defaults = {"accuracy": 0.812, "precision": 0.788, "recall": 0.761,
                "f1": 0.745, "image_auroc": 0.812, "pixel_auroc": 0.0}
    return defaults.get(key, 0.0)


def _demo_a(key: str) -> float:
    defaults = {"accuracy": 0.871, "precision": 0.856, "recall": 0.839,
                "f1": 0.823, "image_auroc": 0.891, "pixel_auroc": 0.0}
    return defaults.get(key, 0.0)
