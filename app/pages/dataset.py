"""
Dataset Management Page — DefectForge
Browse real and synthetic images, approve/reject, and export metadata.
"""
from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.dataset import DatasetManager
from src.generation import SyntheticDefectGenerator

CATEGORIES = ["metal_nut", "bottle", "screw", "wood", "carpet"]
PAGE_SIZE  = 12


def render() -> None:
    st.title("📁 Dataset Management")
    st.markdown("View, validate and manage real and synthetic image datasets.")
    st.markdown("---")

    category = st.sidebar.selectbox("Active Category", CATEGORIES)
    dm       = DatasetManager(data_root="data", category=category)
    counts   = dm.scan_dataset()

    # --- Summary metrics ---
    cols = st.columns(5)
    cols[0].metric("Train Normal",    counts.get("train_normal",       0))
    cols[1].metric("Test Normal",     counts.get("test_normal",        0))
    cols[2].metric("Test Defective",  counts.get("test_defect",        0))
    cols[3].metric("Synthetic OK",    counts.get("synthetic_approved", 0))
    cols[4].metric("Total",           sum(counts.values()))

    st.markdown("---")

    tab_real, tab_syn, tab_pending, tab_export = st.tabs(
        ["Real Images", "Approved Synthetic", "Pending Review", "Export"]
    )

    with tab_real:
        _browse_real(category)

    with tab_syn:
        _browse_synthetic("approved")

    with tab_pending:
        _browse_pending()

    with tab_export:
        _export_panel(dm)


def _browse_real(category: str) -> None:
    st.subheader("Real Dataset Images")
    subset = st.radio("Subset", ["train/good", "test/good", "test/defects"], horizontal=True)

    if subset == "train/good":
        base = Path("data/raw") / category / "train" / "good"
    elif subset == "test/good":
        base = Path("data/raw") / category / "test" / "good"
    else:
        base = Path("data/raw") / category / "test"

    images = _collect_images(base)
    _paginated_gallery(images, key_prefix="real")


def _browse_synthetic(status: str) -> None:
    st.subheader(f"Synthetic Images — {status.title()}")
    images = _collect_images(Path("data/synthetic") / status)
    _paginated_gallery(images, key_prefix=f"syn_{status}")


def _browse_pending() -> None:
    st.subheader("Pending Review")
    gen     = SyntheticDefectGenerator(output_dir="data/synthetic")
    pending = gen.list_pending()

    if not pending:
        st.info("No images pending review.")
        return

    st.write(f"**{len(pending)} images** awaiting approval.")
    cols_per_row = 4
    for row_start in range(0, len(pending), cols_per_row):
        cols = st.columns(cols_per_row)
        for col_idx, img_path in enumerate(pending[row_start : row_start + cols_per_row]):
            c = cols[col_idx]
            if img_path.exists():
                img = PILImage.open(img_path)
                c.image(img, caption=img_path.stem[:10], use_column_width=True)
                a_col, r_col = c.columns(2)
                if a_col.button("✅", key=f"approve_{img_path.stem}_{row_start}"):
                    gen.approve(img_path.stem)
                    st.rerun()
                if r_col.button("❌", key=f"reject_{img_path.stem}_{row_start}"):
                    gen.reject(img_path.stem)
                    st.rerun()


def _export_panel(dm: DatasetManager) -> None:
    st.subheader("Export Catalog")
    st.markdown(
        "Export the full image catalog as a JSON Lines file. "
        "Each line contains the image path, label, split, and other metadata."
    )
    if st.button("📥 Export Catalog"):
        out_path = Path("outputs/evaluation/catalog.jsonl")
        dm.export_catalog(out_path)
        st.success(f"Catalog exported → `{out_path}`")

        with open(out_path, "r") as f:
            content = f.read()
        st.download_button(
            "⬇️ Download catalog.jsonl",
            data=content,
            file_name="catalog.jsonl",
            mime="application/jsonl",
        )


def _collect_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    exts   = {".png", ".jpg", ".jpeg", ".bmp"}
    images = []
    for ext in exts:
        images.extend(directory.rglob(f"*{ext}"))
    return sorted(images)


def _paginated_gallery(images: list[Path], key_prefix: str) -> None:
    if not images:
        st.info("No images found in this directory.")
        return

    total_pages = max(1, (len(images) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = st.number_input(
        f"Page (1–{total_pages})",
        min_value=1, max_value=total_pages, value=1,
        key=f"{key_prefix}_page",
    )
    start = (page - 1) * PAGE_SIZE
    batch = images[start : start + PAGE_SIZE]

    cols_per_row = 4
    for row_start in range(0, len(batch), cols_per_row):
        cols = st.columns(cols_per_row)
        for idx, img_path in enumerate(batch[row_start : row_start + cols_per_row]):
            if img_path.exists():
                cols[idx].image(
                    PILImage.open(img_path),
                    caption=img_path.stem[:12],
                    use_column_width=True,
                )

    st.caption(
        f"Showing images {start + 1}–{min(start + PAGE_SIZE, len(images))} "
        f"of {len(images)} total."
    )
