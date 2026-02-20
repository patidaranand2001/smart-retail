"""
app.py — Streamlit Dashboard for Smart Retail Analytics System

Run with:   streamlit run app.py
"""

import time
import tempfile
import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

from processor import RetailProcessor
from config import ZONES

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark premium theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #111827 60%, #0d1b2a 100%);
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(17, 24, 39, 0.95);
    border-right: 1px solid rgba(99, 102, 241, 0.3);
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: rgba(99, 102, 241, 0.1);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 12px;
    padding: 16px;
    backdrop-filter: blur(12px);
}

/* Zone badges row */
.zone-badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
    margin: 4px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.4);
    color: #a5b4fc;
}

/* Progress bars */
div[data-testid="stProgress"] > div {
    background-color: rgba(99,102,241,0.3) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(99,102,241,0.45);
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #94a3b8;
    border-bottom: 2px solid transparent;
}
.stTabs [aria-selected="true"] {
    color: #a5b4fc !important;
    border-bottom: 2px solid #6366f1 !important;
}

/* Headers */
h1 { color: #a5b4fc; }
h2, h3 { color: #c7d2fe; }

/* File uploader */
.stFileUploader {
    border: 2px dashed rgba(99,102,241,0.45);
    border-radius: 12px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "processor": None,
        "processing": False,
        "done": False,
        "total_count_history": [],
        "zone_count_history": {z["name"]: [] for z in ZONES},
        "last_frame_rgb": None,
        "frame_count": 0,
        "total_frames": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Retail Analytics")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Upload a store video to analyse.",
    )

    st.markdown("#### ⚙️ Processing Options")
    skip_frames = st.slider(
        "Frame skip (speed vs. accuracy)",
        min_value=1, max_value=10, value=2,
        help="Process every Nth frame. Higher = faster but less accurate.",
    )
    show_heatmap_live = st.checkbox("Show heatmap overlay live", value=True)

    st.markdown("#### 📐 Defined Zones")
    for z in ZONES:
        r, g, b = z["color"][2], z["color"][1], z["color"][0]
        st.markdown(
            f'<span class="zone-badge" style="border-color:rgb({r},{g},{b});'
            f'color:rgb({r},{g},{b})">■ {z["name"]}</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    process_btn = st.button("▶  Process Video", use_container_width=True, type="primary")
    reset_btn   = st.button("↺  Reset", use_container_width=True)

    if reset_btn:
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("🛒 Smart Retail Analytics System")
st.markdown(
    "Real-time customer tracking · Zone occupancy · Heatmap generation"
    " — powered by **YOLOv8 + ByteTrack + Supervision**"
)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_live, tab_heatmap, tab_charts = st.tabs(
    ["📹  Live Feed", "🌡️  Heatmap", "📊  Analytics"]
)

# ── Live Feed tab ─────────────────────────────────────────────────────────────
with tab_live:
    col_vid, col_metrics = st.columns([3, 1])

    with col_vid:
        st.markdown("#### Annotated Video")
        frame_placeholder = st.empty()

        if st.session_state.last_frame_rgb is not None:
            frame_placeholder.image(
                st.session_state.last_frame_rgb,
                use_container_width=True,
                caption="Last processed frame",
            )
        else:
            frame_placeholder.info("Upload a video and click **▶ Process Video** to start.")

        progress_bar = st.progress(0, text="Ready")

    with col_metrics:
        st.markdown("#### Live Metrics")
        total_placeholder = st.empty()
        zone_placeholders  = {z["name"]: st.empty() for z in ZONES}
        fps_placeholder    = st.empty()

# ── Heatmap tab ──────────────────────────────────────────────────────────────
with tab_heatmap:
    st.markdown("#### Cumulative Customer Heatmap")
    st.caption("Brighter/warmer regions = areas where customers spent the most time.")
    heatmap_placeholder = st.empty()
    heatmap_placeholder.info("Heatmap will appear here after processing.")

# ── Analytics tab ─────────────────────────────────────────────────────────────
with tab_charts:
    st.markdown("#### Occupancy Over Time")
    chart_placeholder = st.empty()
    chart_placeholder.info("Charts will appear here after processing begins.")

# ─────────────────────────────────────────────────────────────────────────────
# Processing loop
# ─────────────────────────────────────────────────────────────────────────────
def _build_occupancy_chart(zone_history: dict, frame_total: int) -> go.Figure:
    """Build a Plotly line chart for zone occupancy over frames."""
    fig = go.Figure()
    colours = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]
    for i, (zone_name, counts) in enumerate(zone_history.items()):
        if counts:
            fig.add_trace(go.Scatter(
                y=counts,
                name=zone_name,
                mode="lines",
                line=dict(color=colours[i % len(colours)], width=2),
                fill="tozeroy",
                fillcolor=colours[i % len(colours)].replace(")", ",0.08)").replace("rgb", "rgba"),
            ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.5)",
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(
            title="Frame", gridcolor="rgba(99,102,241,0.15)",
            showgrid=True,
        ),
        yaxis=dict(
            title="People in Zone", gridcolor="rgba(99,102,241,0.15)",
            showgrid=True,
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(99,102,241,0.3)"),
        margin=dict(l=40, r=20, t=20, b=40),
    )
    return fig


def _build_heatmap_figure(heatmap_array: np.ndarray, frame_rgb: np.ndarray | None) -> go.Figure:
    """Build a Plotly heatmap figure."""
    coloured = cv2.applyColorMap(heatmap_array, cv2.COLORMAP_JET)
    coloured_rgb = cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)
    fig = px.imshow(coloured_rgb, aspect="auto")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig


def _render_metrics(total: int, zone_counts: dict):
    """Update the sidebar-column metrics placeholders."""
    total_placeholder.metric("👥 Total People", total)
    for zone_name, ph in zone_placeholders.items():
        count = zone_counts.get(zone_name, 0)
        ph.metric(f"📍 {zone_name}", count)


if process_btn and uploaded_file is not None:
    # ── Save upload to temp file ──────────────────────────────────────────
    suffix = "." + uploaded_file.name.rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # ── Init / reset processor ────────────────────────────────────────────
    if st.session_state.processor is None:
        st.session_state.processor = RetailProcessor()
    else:
        st.session_state.processor.reset()

    proc: RetailProcessor = st.session_state.processor

    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    st.session_state.total_frames = total_frames

    frame_idx = 0
    t_start = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Skip frames for speed
        if frame_idx % skip_frames != 0:
            continue

        # ── Process ─────────────────────────────────────────────────────
        annotated_bgr, metrics = proc.process_frame(frame)

        # ── Convert to RGB for display ───────────────────────────────────
        if show_heatmap_live:
            display_frame = annotated_bgr   # already has heatmap blended
        else:
            display_frame = annotated_bgr
        display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        st.session_state.last_frame_rgb = display_rgb

        # ── Update live feed ─────────────────────────────────────────────
        with tab_live:
            frame_placeholder.image(display_rgb, use_container_width=True)
            progress_val = min(frame_idx / max(total_frames, 1), 1.0)
            elapsed = time.time() - t_start
            fps_now = frame_idx / max(elapsed, 0.001)
            progress_bar.progress(
                progress_val,
                text=f"Frame {frame_idx}/{total_frames} | {fps_now:.1f} fps",
            )
            _render_metrics(metrics["total_count"], metrics["zone_counts"])
            fps_placeholder.caption(f"⚡ {fps_now:.1f} fps")

        # ── Update occupancy chart every 30 processed frames ─────────────
        if proc.frame_count % 30 == 0:
            with tab_charts:
                fig_chart = _build_occupancy_chart(
                    proc.zone_count_history, proc.frame_count
                )
                chart_placeholder.plotly_chart(
                    fig_chart, use_container_width=True, key=f"chart_{proc.frame_count}"
                )

    cap.release()

    # ── Final heatmap render ──────────────────────────────────────────────
    hm_array = proc.get_heatmap_array()
    if hm_array is not None and st.session_state.last_frame_rgb is not None:
        last_bgr = cv2.cvtColor(st.session_state.last_frame_rgb, cv2.COLOR_RGB2BGR)
        hm_fig = _build_heatmap_figure(hm_array, last_bgr)
        with tab_heatmap:
            heatmap_placeholder.plotly_chart(hm_fig, use_container_width=True, key="heatmap_final")

    # ── Final analytics chart ─────────────────────────────────────────────
    with tab_charts:
        fig_final = _build_occupancy_chart(proc.zone_count_history, proc.frame_count)
        chart_placeholder.plotly_chart(fig_final, use_container_width=True, key="chart_final")

    with tab_live:
        progress_bar.progress(1.0, text="✅  Processing complete!")

    st.session_state.done = True

elif process_btn and uploaded_file is None:
    st.warning("⚠️  Please upload a video file first.")

# ── If already done, restore final heatmap & chart ────────────────────────────
if st.session_state.done and st.session_state.processor is not None:
    proc = st.session_state.processor
    hm_array = proc.get_heatmap_array()

    if hm_array is not None and st.session_state.last_frame_rgb is not None:
        last_bgr = cv2.cvtColor(st.session_state.last_frame_rgb, cv2.COLOR_RGB2BGR)
        hm_fig = _build_heatmap_figure(hm_array, last_bgr)
        with tab_heatmap:
            heatmap_placeholder.plotly_chart(hm_fig, use_container_width=True, key="heatmap_restore")

    if proc.zone_count_history:
        with tab_charts:
            fig_restore = _build_occupancy_chart(proc.zone_count_history, proc.frame_count)
            chart_placeholder.plotly_chart(fig_restore, use_container_width=True, key="chart_restore")

    if st.session_state.last_frame_rgb is not None:
        with tab_live:
            frame_placeholder.image(
                st.session_state.last_frame_rgb,
                use_container_width=True,
                caption="Last processed frame",
            )
