"""
DefectForge — Streamlit Entry Point
Run with:  streamlit run app/main.py
"""

import streamlit as st

st.set_page_config(
    page_title="DefectForge",
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------------
st.sidebar.image(
    "https://img.shields.io/badge/DefectForge-v1.0-blue?style=for-the-badge",
    use_column_width=True,
)
st.sidebar.title("🔩 DefectForge")
st.sidebar.caption("AI-Powered Industrial Defect Detection & Synthetic Generation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    options=[
        "🏠 Home",
        "🔍 Defect Detection",
        "🎨 Synthetic Generation",
        "📁 Dataset Management",
        "📊 Model Evaluation",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Academic Project · v1.0**  
    AIML · 3rd Year · 2026  
    """,
    unsafe_allow_html=False,
)

# ------------------------------------------------------------------
# Page routing
# ------------------------------------------------------------------
if page == "🏠 Home":
    from pages.home import render
    render()
elif page == "🔍 Defect Detection":
    from pages.detection import render
    render()
elif page == "🎨 Synthetic Generation":
    from pages.generation import render
    render()
elif page == "📁 Dataset Management":
    from pages.dataset import render
    render()
elif page == "📊 Model Evaluation":
    from pages.evaluation import render
    render()
