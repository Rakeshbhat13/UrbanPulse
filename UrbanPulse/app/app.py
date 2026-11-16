"""UrbanPulse — AI-Based Crowd Safety Monitoring Dashboard.

Streamlit web application aligned with academic project specifications:
1. Overview: Duration, people detected, max/avg crowd count, movement status, anomaly score, alerts.
2. Video Analysis: Upload, run YOLO11n + ByteTrack + LSTM inference, show progress & annotated video.
3. Crowd Analytics: People count, movement speed, and anomaly score Plotly charts with statistics.
4. Event Timeline: Detected events log with timestamps, anomaly scores, event types, and review statuses.
5. Reports: Export annotated video, telemetry CSV, event log CSV, and summary report.
6. Model Evaluation: Real validation and held-out test metrics loaded from trained model artifacts.
"""

import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import alert

try:
    import streamlit as st
    import plotly.graph_objects as go
except ImportError:
    st = None


# ── Theme & Custom CSS ───────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp { font-family: 'Inter', sans-serif; }

    /* CCTV Control Room Aesthetic Header */
    .up-header {
        background: linear-gradient(135deg, #090918 0%, #12122c 50%, #0d0d22 100%);
        padding: 1.3rem 2rem;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.18);
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .up-header h1 {
        color: #f1f5f9; font-size: 1.55rem; margin: 0; font-weight: 700;
        letter-spacing: -0.3px;
    }
    .up-header .subtitle {
        color: #94a3b8; font-size: 0.82rem; margin: 0.25rem 0 0 0;
    }
    .up-badge {
        display: inline-block; padding: 0.35rem 1rem; border-radius: 20px;
        font-weight: 600; font-size: 0.78rem; letter-spacing: 0.3px;
    }
    .up-badge-ready  { background: #064e3b; color: #34d399; border: 1px solid #059669; }
    .up-badge-alert  { background: #7f1d1d; color: #f87171; border: 1px solid #dc2626; }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #101026, #161636);
        border: 1px solid rgba(99, 102, 241, 0.12);
        border-radius: 10px; padding: 0.75rem 1rem;
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important; font-size: 0.72rem !important;
        text-transform: uppercase; letter-spacing: 0.8px; font-weight: 600;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e2e8f0 !important; font-weight: 700 !important;
    }

    /* Section labels */
    .section-label {
        color: #a5b4fc; font-size: 0.72rem; text-transform: uppercase;
        letter-spacing: 1.2px; font-weight: 700; margin-bottom: 0.6rem;
    }
</style>
"""

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(11, 11, 26, 0.95)",
    plot_bgcolor="rgba(15, 15, 35, 0.45)",
    font=dict(family="Inter, sans-serif", size=12, color="#cbd5e1"),
    margin=dict(l=48, r=16, t=36, b=36),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


# ── Configuration & Artifact Helpers ─────────────────────────────────────────

def load_saved_config() -> dict:
    """Load model configuration if available."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "models", "urbanpulse_config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def load_saved_eval_metrics() -> dict | None:
    """Load real model evaluation metrics if available."""
    metrics_path = os.path.join(os.path.dirname(__file__), "..", "models", "urbanpulse_eval_metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None


# ── Demo Telemetry Generator ─────────────────────────────────────────────────

def generate_demo_telemetry(clip_id: int = 1, total_frames: int = 625, fps: int = 30) -> pd.DataFrame:
    """Generate simulated crowd telemetry for offline exploration."""
    rng = np.random.default_rng(clip_id * 42)
    frames = np.arange(total_frames)
    onset = 496 if clip_id == 1 else int(total_frames * 0.75)

    person_count = rng.integers(12, 16, size=total_frames)
    median_speed = np.clip(rng.normal(15.0, 3.0, size=total_frames), 5.0, 35.0)
    max_speed = median_speed * rng.uniform(1.5, 2.5, size=total_frames)
    probs = rng.uniform(0.01, 0.08, size=total_frames)

    # Simulate sudden dispersal at onset
    m = frames >= onset
    person_count[m] = np.maximum(0, person_count[m] - (frames[m] - onset) // 15)
    median_speed[m] += np.minimum(80.0, (frames[m] - onset) * 1.5) + rng.normal(0, 5, size=m.sum())
    max_speed[m] = median_speed[m] * rng.uniform(1.3, 2.0, size=m.sum())
    probs[m] = np.minimum(0.99, 0.92 + (frames[m] - onset) * 0.005 + rng.uniform(0, 0.04, size=m.sum()))

    # Isolated spike to demonstrate debounce resistance
    probs[min(180, total_frames // 3)] = 0.94

    return pd.DataFrame({
        "frame": frames,
        "timestamp_sec": frames / fps,
        "person_count": person_count,
        "median_speed": np.round(median_speed, 2),
        "avg_speed": np.round(median_speed * 0.92, 2),
        "max_speed": np.round(max_speed, 2),
        "speed_std": np.round(median_speed * 0.35, 2),
        "speed_iqr": np.round(median_speed * 0.40, 2),
        "flow_consistency": np.where(m, 0.15, 0.85),
        "direction_variation": np.where(m, 0.85, 0.15),
        "anomaly_probability": np.round(probs, 4),
    })


# ── Chart Builders ───────────────────────────────────────────────────────────

def _chart_crowd_count(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp_sec"], y=df["person_count"],
        mode="lines", name="People Detected",
        line=dict(color="#38bdf8", width=2),
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.08)",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title="Crowd Count Over Time",
                      xaxis_title="Time (seconds)", yaxis_title="People Count", height=260)
    return fig


def _chart_speed(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if "avg_speed" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["timestamp_sec"], y=df["avg_speed"],
            mode="lines", name="Average Speed", line=dict(color="#34d399", width=2),
        ))
    if "median_speed" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["timestamp_sec"], y=df["median_speed"],
            mode="lines", name="Median Speed", line=dict(color="#a78bfa", width=2),
        ))
    if "max_speed" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["timestamp_sec"], y=df["max_speed"],
            mode="lines", name="Peak Speed",
            line=dict(color="#fbbf24", width=1.5, dash="dot"), opacity=0.7,
        ))
    fig.update_layout(**PLOTLY_LAYOUT, title="Movement Speed Over Time (pixels/second)",
                      xaxis_title="Time (seconds)", yaxis_title="Speed (px/s)", height=260)
    return fig


def _chart_anomaly(df: pd.DataFrame, events: list, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp_sec"], y=df["anomaly_probability"],
        mode="lines", name="Anomaly Score", line=dict(color="#f87171", width=2),
    ))
    fig.add_hline(
        y=threshold, line_dash="dash", line_color="#fbbf24",
        annotation_text=f"Threshold ({threshold:.2f})",
        annotation_position="top left", annotation_font_color="#fbbf24",
    )

    fps = 30.0
    if len(df) > 1 and df["timestamp_sec"].iloc[-1] > 0:
        fps = len(df) / df["timestamp_sec"].iloc[-1]

    for ev in events:
        start_t = getattr(ev, "start_time_sec", ev.start_frame / fps)
        end_t = getattr(ev, "end_time_sec", ev.end_frame / fps)
        fig.add_vrect(
            x0=start_t, x1=end_t,
            fillcolor="rgba(248, 113, 113, 0.15)",
            line=dict(color="rgba(248, 113, 113, 0.4)", width=1),
            annotation_text="⚠ Anomaly Alert", annotation_position="top left",
            annotation_font_color="#f87171",
        )
    fig.update_layout(**PLOTLY_LAYOUT, title="LSTM Anomaly Probability & Persistent Alert Intervals",
                      xaxis_title="Time (seconds)", yaxis_title="Probability [0, 1]",
                      yaxis_range=[0, 1.05], height=260)
    return fig


# ── Renderers ────────────────────────────────────────────────────────────────

def _render_header(has_alert: bool = False):
    badge = ("up-badge-alert", "⚠ ALERT ACTIVE") if has_alert else ("up-badge-ready", "● SYSTEM READY")
    st.markdown(f"""
    <div class="up-header">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <h1>🚨 URBANPULSE — AI Crowd Monitoring Dashboard</h1>
                <p class="subtitle">YOLO11n Person Detection · ByteTrack Multi-Person Tracking · LSTM Sequence Anomaly Classifier</p>
            </div>
            <span class="up-badge {badge[0]}">{badge[1]}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _render_overview(df: pd.DataFrame, frame_idx: int, events: list, duration_sec: float):
    """Section 1: Complete KPI overview metrics."""
    with st.container(border=True):
        st.markdown('<p class="section-label">System Overview & Live Telemetry</p>', unsafe_allow_html=True)
        row = df.iloc[min(frame_idx, len(df) - 1)]
        is_alert = row.get("alert_status", "NORMAL") == "ABNORMAL_MOVEMENT"

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Video Duration", f"{duration_sec:.1f}s")
        c2.metric("Current People", int(row["person_count"]))
        c3.metric("Max Crowd Count", int(df["person_count"].max()))
        c4.metric("Avg Crowd Count", f"{df['person_count'].mean():.1f}")
        c5.metric("Movement Status", "⚠️ POTENTIALLY ABNORMAL" if is_alert else "✅ NORMAL")
        c6.metric("Anomaly Score", f"{row['anomaly_probability']:.3f}")


def _render_video_viewport(result=None, frame_idx: int = 0, fps: float = 30.0):
    """Section 2: CCTV video playback with tracking overlays and frame inspector."""
    with st.container(border=True):
        st.markdown('<p class="section-label">CCTV Analysis Viewport</p>', unsafe_allow_html=True)
        if result and result.annotated_video_path and os.path.exists(result.annotated_video_path):
            v_tab1, v_tab2 = st.tabs(["📸 Frame Inspector (Synced to Timeline Slider)", "▶ Continuous Video Playback"])

            with v_tab1:
                try:
                    import cv2
                    cap = cv2.VideoCapture(result.annotated_video_path)
                    total_v_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    target_frame = min(max(0, frame_idx), max(0, total_v_frames - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    cap.release()
                    if ret and frame is not None:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        t_sec = frame_idx / fps if fps > 0 else 0.0
                        st.image(
                            frame_rgb,
                            caption=f"Frame #{frame_idx} ({t_sec:.2f}s) — YOLO11n Detections, ByteTrack IDs & Alert Overlays",
                            use_container_width=True,
                        )
                    else:
                        st.warning(f"Could not load frame #{frame_idx}.")
                except Exception as e:
                    st.error(f"Error loading frame: {e}")

            with v_tab2:
                try:
                    with open(result.annotated_video_path, "rb") as vf:
                        v_bytes = vf.read()
                    st.video(v_bytes, format="video/mp4")
                except Exception:
                    st.video(result.annotated_video_path)
        else:
            st.info(
                "📹 Upload a CCTV or crowd video above and click **Analyze Video**. "
                "The pipeline detects people with YOLO11n, tracks IDs via ByteTrack, "
                "extracts 10 crowd features, and evaluates sequences with the trained LSTM."
            )


def _render_charts(df: pd.DataFrame, events: list, threshold: float):
    """Section 3: Crowd Analytics (Count, Speed, Anomaly Score)."""
    with st.container(border=True):
        st.markdown('<p class="section-label">Crowd Analytics & Dynamics</p>', unsafe_allow_html=True)
        st.plotly_chart(_chart_crowd_count(df), use_container_width=True, key="c_count")

    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.plotly_chart(_chart_speed(df), use_container_width=True, key="c_speed")
    with col_r:
        with st.container(border=True):
            st.plotly_chart(_chart_anomaly(df, events, threshold), use_container_width=True, key="c_anom")

    # Movement Statistics Card
    with st.container(border=True):
        st.markdown('<p class="section-label">Aggregate Movement Kinematics</p>', unsafe_allow_html=True)
        s1, s2, s3, s4, s5 = st.columns(5)
        avg_v = df["avg_speed"].mean() if "avg_speed" in df.columns else 0.0
        med_v = df["median_speed"].median() if "median_speed" in df.columns else 0.0
        peak_v = df["max_speed"].max() if "max_speed" in df.columns else 0.0
        std_v = df["speed_std"].mean() if "speed_std" in df.columns else 0.0
        flow_v = df["flow_consistency"].mean() if "flow_consistency" in df.columns else 0.0

        s1.metric("Mean Speed", f"{avg_v:.1f} px/s")
        s2.metric("Median Speed", f"{med_v:.1f} px/s")
        s3.metric("Peak Speed", f"{peak_v:.1f} px/s")
        s4.metric("Speed Variation", f"{std_v:.1f} px/s")
        s5.metric("Flow Consistency", f"{flow_v:.2f}")


def _render_event_table(events: list, fps: float = 30.0):
    """Section 4: Event Timeline & Review Panel."""
    with st.container(border=True):
        st.markdown('<p class="section-label">Event Timeline & Operator Review Log</p>', unsafe_allow_html=True)

        if not events:
            st.info("No persistent abnormal crowd movement events detected with the current sensitivity.")
            return

        rows = []
        for i, ev in enumerate(events, 1):
            t0 = getattr(ev, "start_time_sec", ev.start_frame / fps)
            t1 = getattr(ev, "end_time_sec", ev.end_frame / fps)
            dur = getattr(ev, "duration_sec", max(0.0, t1 - t0))
            score = getattr(ev, "peak_score", 0.0)
            event_type = getattr(ev, "event_type", "Potentially Abnormal Movement")
            review_status = getattr(ev, "review_status", "Pending Review")

            rows.append({
                "Event #": i,
                "Time Window": f"{alert.format_timestamp(t0)} – {alert.format_timestamp(t1)}",
                "Duration": f"{dur:.1f}s",
                "Peak Anomaly Score": f"{score:.3f}",
                "Event Classification": event_type,
                "Operator Status": review_status,
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "ℹ️ **Safety Nomenclature Notice:** All alerts are designated as *Potentially Abnormal Movement* "
            "for verification by security operators. System outputs reflect statistical motion divergence, "
            "not certified emergency conclusions."
        )


def _render_reports_section(result=None, df: pd.DataFrame = None, events: list = None):
    """Section 5: Export and Reporting Facilities."""
    with st.container(border=True):
        st.markdown('<p class="section-label">Reports & Data Exports</p>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)

        # 1. Telemetry CSV
        if df is not None and not df.empty:
            csv_telemetry = df.to_csv(index=False).encode("utf-8")
            c1.download_button(
                label="📄 Export Telemetry CSV",
                data=csv_telemetry,
                file_name="urbanpulse_telemetry.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            c1.button("📄 Export Telemetry CSV", disabled=True, use_container_width=True)

        # 2. Events Log CSV
        if events:
            ev_records = [ev.to_dict() if hasattr(ev, "to_dict") else {
                "start_frame": ev.start_frame, "end_frame": ev.end_frame, "peak_score": ev.peak_score
            } for ev in events]
            csv_events = pd.DataFrame(ev_records).to_csv(index=False).encode("utf-8")
            c2.download_button(
                label="📋 Export Alert Events CSV",
                data=csv_events,
                file_name="urbanpulse_events_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            c2.button("📋 Export Alert Events CSV", disabled=True, use_container_width=True)

        # 3. Analysis Summary Report (JSON/Text)
        if result and result.metadata:
            summary = {
                "system": "UrbanPulse Crowd Safety Monitor",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "metadata": result.metadata,
                "event_count": len(events or []),
                "max_crowd_count": int(df["person_count"].max()) if df is not None and not df.empty else 0,
                "avg_crowd_count": float(df["person_count"].mean()) if df is not None and not df.empty else 0.0,
            }
            c3.download_button(
                label="📑 Export Summary JSON",
                data=json.dumps(summary, indent=2),
                file_name="urbanpulse_summary.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            c3.button("📑 Export Summary JSON", disabled=True, use_container_width=True)

        # 4. Annotated Video Download
        if result and result.annotated_video_path and os.path.exists(result.annotated_video_path):
            with open(result.annotated_video_path, "rb") as vf:
                v_bytes = vf.read()
            c4.download_button(
                label="🎬 Download Annotated Video",
                data=v_bytes,
                file_name="urbanpulse_analyzed_cctv.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        else:
            c4.button("🎬 Download Annotated Video", disabled=True, use_container_width=True)


# ── Modes ────────────────────────────────────────────────────────────────────

def _mode_video_analysis(threshold, raise_after, clear_after):
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎬 Video Processing")
    frame_skip = st.sidebar.select_slider(
        "Frame Skip", options=[1, 2, 3, 5, 10], value=2,
        help="Process every Nth frame. Higher = faster on laptop CPU.",
    )

    has_alert = False
    if "result" in st.session_state and st.session_state.result:
        has_alert = any(s == "ABNORMAL_MOVEMENT" for s in st.session_state.result.statuses)
    _render_header(has_alert)

    with st.container(border=True):
        st.markdown('<p class="section-label">Video Input & Analysis Execution</p>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload CCTV / Crowd Video", type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed",
        )
        c_btn, _ = st.columns([1, 3])
        with c_btn:
            go_btn = st.button("🔍 Analyze Video", type="primary",
                               disabled=uploaded is None, use_container_width=True)

    if go_btn and uploaded is not None:
        from src import pipeline

        tmp = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp, uploaded.name)
        with open(tmp_path, "wb") as f:
            f.write(uploaded.getbuffer())

        out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
        bar = st.progress(0, text="Initializing YOLO11n + ByteTrack pipeline...")

        try:
            result = pipeline.process_video(
                video_path=tmp_path, output_dir=out_dir,
                threshold=threshold, raise_after=raise_after,
                clear_after=clear_after, frame_skip=frame_skip,
                progress_callback=lambda f: bar.progress(
                    min(f, 1.0), text=f"Analyzing frames… {f*100:.0f}%"
                ),
            )
            bar.progress(1.0, text="✅ Video analysis complete!")
            st.session_state.result = result
        except Exception as e:
            st.error(f"Processing failed: {e}")
            return
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if "result" in st.session_state and st.session_state.result:
        result = st.session_state.result
        df, events = result.telemetry, result.events
        fps = result.metadata.get("fps", 30.0)
        dur = result.metadata.get("duration_sec", len(df) / fps)

        frame_idx = st.slider("Scrub Video Timeline (Frame)", 0, max(len(df) - 1, 0), 0, key="v_scrub")
        _render_overview(df, frame_idx, events, dur)

        # Status Alert Banner
        row = df.iloc[min(frame_idx, len(df) - 1)]
        if row.get("alert_status") == "ABNORMAL_MOVEMENT":
            st.error(
                f"🚨 **POTENTIALLY ABNORMAL MOVEMENT DETECTED** — Frame {int(row['frame'])} "
                f"({row['timestamp_sec']:.1f}s) | Model Probability: {row['anomaly_probability']:.3f}"
            )
        else:
            st.success("🟢 **Normal movement patterns observed** — No anomalies detected at current frame.")

        _render_video_viewport(result, frame_idx, fps)
        _render_charts(df, events, threshold)
        _render_event_table(events, fps)
        _render_reports_section(result, df, events)
    else:
        _render_video_viewport()
        _render_reports_section()


def _mode_demo(threshold, raise_after, clear_after):
    scenario = st.sidebar.selectbox(
        "Demonstration Scenario", [
            "Clip 01 — Lawn Scene: Normal Meandering Walk then Sudden Panic Dispersal (Frame 496)",
            "Clip 02 — Lawn Scene: Alternate Crowd Flow Sequence",
        ],
    )
    cid = 1 if "Clip 01" in scenario else 2
    df = generate_demo_telemetry(clip_id=cid)

    statuses, events = alert.run_alert_pipeline(
        frames=df["frame"].tolist(),
        probabilities=df["anomaly_probability"].tolist(),
        threshold=threshold, raise_after=raise_after, clear_after=clear_after,
        fps=30.0,
    )
    df["alert_status"] = statuses
    has_alert = any(s == "ABNORMAL_MOVEMENT" for s in statuses)
    _render_header(has_alert)

    dur = len(df) / 30.0
    frame_idx = st.slider("Scrub Timeline (Frame)", 0, len(df) - 1, len(df) - 1, key="d_scrub")
    _render_overview(df, frame_idx, events, dur)

    row = df.iloc[frame_idx]
    if row["alert_status"] == "ABNORMAL_MOVEMENT":
        st.error(
            f"🚨 **POTENTIALLY ABNORMAL MOVEMENT DETECTED** — Frame {frame_idx} "
            f"({row['timestamp_sec']:.1f}s) | Score: {row['anomaly_probability']:.3f}"
        )
    else:
        st.success("🟢 **Normal movement patterns observed** — No anomalies at current frame.")

    _render_charts(df, events, threshold)
    _render_event_table(events)
    _render_reports_section(None, df, events)


def _mode_evaluation():
    _render_header(False)
    metrics = load_saved_eval_metrics()

    with st.container(border=True):
        st.markdown('<p class="section-label">LSTM Sequence Classifier Architecture</p>', unsafe_allow_html=True)
        st.markdown(
            "**Architecture:** `Input(30, 10)` → `LSTM(32, recurrent_dropout=0.2)` → "
            "`Dense(16, ReLU)` → `Dropout(0.2)` → `Dense(1, Sigmoid)`  \n"
            "**Features Extracted (10):** Person Count, Average Speed, Median Speed, "
            "Speed IQR, Speed Std, Max Speed, Flow Consistency ($R$), Direction Variation ($1-R$), "
            "Count Delta, Rolling Count Delta.  \n"
            "**Leakage-Safe Clip Splits:** Train `[1, 3, 5, 7, 8, 11]` · Validation `[4, 9]` · Held-Out Test `[2, 6, 10]`."
        )

    if not metrics:
        st.warning("⚠️ Real evaluation metrics not found. Please train the model: `python scripts/train_and_evaluate.py`.")
        return

    col_cm, col_cls = st.columns(2)

    # Real Confusion Matrix Heatmap
    with col_cm:
        with st.container(border=True):
            st.markdown('<p class="section-label">Held-Out Test Confusion Matrix (Actual)</p>', unsafe_allow_html=True)
            cm = metrics["confusion_matrix"]
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=["Predicted Normal", "Predicted Abnormal"],
                y=["Actual Normal", "Actual Abnormal"],
                colorscale=[[0, "#0f172a"], [0.5, "#4338ca"], [1, "#ef4444"]],
                text=cm, texttemplate="%{text}",
                textfont=dict(size=20, color="white"), showscale=False,
            ))
            fig_cm.update_layout(**PLOTLY_LAYOUT, height=270,
                                 xaxis_title="Predicted Class", yaxis_title="Actual Ground Truth",
                                 title=None)
            st.plotly_chart(fig_cm, use_container_width=True)

    # Real Classification Metrics
    with col_cls:
        with st.container(border=True):
            st.markdown('<p class="section-label">Model Classification Performance</p>', unsafe_allow_html=True)
            rep = metrics["classification_report"]
            abnorm = rep.get("Abnormal", {})
            norm = rep.get("Normal", {})

            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                name="Validation (Tuned)", marker_color="#38bdf8",
                x=["Precision", "Recall", "F1-Score"],
                y=[metrics.get("val_precision", 0.0), metrics.get("val_recall", 0.0), metrics.get("val_f1", 0.0)],
            ))
            fig_bar.add_trace(go.Bar(
                name="Held-Out Test (Abnormal)", marker_color="#a855f7",
                x=["Precision", "Recall", "F1-Score"],
                y=[abnorm.get("precision", 0.0), abnorm.get("recall", 0.0), abnorm.get("f1-score", 0.0)],
            ))
            fig_bar.update_layout(**PLOTLY_LAYOUT, barmode="group", height=270,
                                  yaxis_range=[0.0, 1.05], title=None)
            st.plotly_chart(fig_bar, use_container_width=True)

    # Summary KPI cards
    with st.container(border=True):
        st.markdown('<p class="section-label">Verified Test Set Metrics</p>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Optimal Threshold", f"{metrics.get('threshold', 0.5):.4f}")
        m2.metric("Abnormal Recall", f"{abnorm.get('recall', 0.0):.3f}")
        m3.metric("Abnormal Precision", f"{abnorm.get('precision', 0.0):.3f}")
        m4.metric("PR-AUC", f"{metrics.get('pr_auc', 0.0):.3f}")
        m5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.3f}")

    # Annotations Table
    with st.container(border=True):
        st.markdown('<p class="section-label">UMN Dataset Annotation Audit (11 Sequences)</p>', unsafe_allow_html=True)
        try:
            from src import annotations
            st.dataframe(annotations.get_annotations(), use_container_width=True, hide_index=True)
            problems = annotations.validate_annotations()
            if not problems:
                st.success("✅ Zero temporal gaps or boundary overlaps across all 7,739 frames.")
            else:
                st.error(f"Annotation validation errors: {problems}")
        except Exception as e:
            st.warning(f"Annotations could not be rendered: {e}")


# ── Main Entrypoint ──────────────────────────────────────────────────────────

def main():
    if st is None:
        print("Install streamlit and plotly: pip install streamlit plotly")
        return

    st.set_page_config(
        page_title="UrbanPulse — AI Crowd Safety Monitoring",
        page_icon="🚨", layout="wide", initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    config = load_saved_config()
    default_threshold = float(config.get("probability_threshold", 0.50))

    # Sidebar Controls
    st.sidebar.header("🕹️ Control Panel")
    mode = st.sidebar.radio(
        "Navigation Mode",
        ["📹 Video Analysis", "📊 Demo Exploration", "🧪 Model Evaluation"],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Alert Persistence Tuning")
    threshold = st.sidebar.slider(
        "Anomaly Decision Threshold",
        min_value=0.10, max_value=0.99, value=default_threshold, step=0.01,
        help="Probability above which a window is considered potentially abnormal.",
    )
    raise_after = st.sidebar.slider(
        "Persistence (Windows to Raise)", 1, 6, 3,
        help="Consecutive windows above threshold required before an alert triggers.",
    )
    clear_after = st.sidebar.slider(
        "Debounce (Windows to Clear)", 1, 6, 3,
        help="Consecutive windows below threshold required before an alert clears.",
    )

    if "📹" in mode:
        _mode_video_analysis(threshold, raise_after, clear_after)
    elif "📊" in mode:
        _mode_demo(threshold, raise_after, clear_after)
    elif "🧪" in mode:
        _mode_evaluation()


if __name__ == "__main__":
    main()
