import hashlib

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np


st.set_page_config(
    page_title="AI Crowd Counting",
    page_icon="\U0001F465",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root { --ink:#17223b; --muted:#64748b; --purple:#6941c6; --pink:#e54b9b; --teal:#17b8a6; --orange:#ff9a55; }
    .stApp {
        color:var(--ink);
        background:radial-gradient(ellipse at 0% 0%,#e8eaff 0,transparent 32%),
                   radial-gradient(ellipse at 100% 3%,#d9f7ff 0,transparent 30%),
                   linear-gradient(145deg,#f8f9ff 0%,#f3f7ff 48%,#fff7fb 100%);
    }
    [data-testid="stHeader"] {background:rgba(248,249,255,.82);}
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#22265a 0%,#363078 52%,#593c92 100%);
        border-right:1px solid rgba(255,255,255,.22);
    }
    [data-testid="stSidebar"] * {color:#f8f7ff !important;}
    [data-testid="stSidebar"] input {color:#17223b !important;}
    [data-testid="stSidebar"] [data-testid="stAlert"] {background:rgba(255,255,255,.12);}
    h1 {color:#25245d !important;font-weight:850 !important;letter-spacing:-.045em;}
    h2,h3 {color:#25245d !important;font-weight:750 !important;}
    p,label,[data-testid="stMarkdownContainer"] {color:#52617b;}
    [data-testid="stMetric"] {
        background:linear-gradient(145deg,#fff 0%,#f0f4ff 100%);
        padding:20px;border-radius:18px;border:1px solid #dfe5f8;
        box-shadow:0 12px 30px rgba(59,65,130,.10);
    }
    [data-testid="stMetricLabel"] {color:#67748c !important;font-weight:700;}
    [data-testid="stMetricValue"] {color:#6042bd !important;font-weight:850;}
    .stButton button {
        color:#fff;background:linear-gradient(100deg,#6246c7,#a64fd4 52%,#e84f91);
        border:0;border-radius:13px;width:100%;min-height:3.1rem;font-weight:800;
        box-shadow:0 10px 22px rgba(112,68,193,.24);transition:all .18s ease;
    }
    .stButton button:hover {color:#fff;border:0;transform:translateY(-2px);box-shadow:0 14px 26px rgba(112,68,193,.34);}
    [data-testid="stFileUploader"] section {background:#fff;border:1px dashed #8c76db;border-radius:16px;}
    [data-testid="stProgressBar"] > div > div {background:linear-gradient(90deg,#16b8a6,#5089ed,#a64fd4,#e84f91);}
    [data-testid="stAlert"] {border-radius:14px;}
    [data-testid="stImage"] img {border-radius:17px;box-shadow:0 12px 32px rgba(35,43,91,.14);}
    [data-testid="stVerticalBlockBorderWrapper"] {background:rgba(255,255,255,.78);border-radius:20px;border-color:#e4e8f5;box-shadow:0 10px 28px rgba(44,58,112,.07);}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

st.sidebar.title("CROWD ANALYTICS")
st.sidebar.markdown("---")
st.sidebar.subheader("Settings")
capacity = st.sidebar.number_input("Venue capacity", min_value=1, value=200)
alert_threshold = st.sidebar.slider(
    "Overcrowding alert threshold (%)",
    min_value=50,
    max_value=100,
    value=80,
    step=5,
    help="Show an alert when estimated occupancy reaches this percentage of venue capacity.",
)
confidence_threshold = st.sidebar.slider(
    "Detection confidence threshold",
    min_value=0.05,
    max_value=0.5,
    value=0.1,
    step=0.05,
    help="Lower values may detect more people, but can include false detections.",
)
image_size = st.sidebar.select_slider(
    "Inference image size",
    options=[640, 960, 1280, 1600],
    value=1280,
    help="Larger sizes can help detect smaller or distant people, but take longer.",
)
iou_threshold = st.sidebar.slider(
    "NMS IoU threshold", min_value=0.3, max_value=0.9, value=0.7, step=0.05
)
st.sidebar.info("Upload a crowd photograph and click ANALYZE CROWD to start.")

st.markdown(
    """
    <div style="padding:30px 34px;margin:4px 0 24px;border-radius:24px;
    background:linear-gradient(110deg,#34317d 0%,#6851c8 48%,#dd4f9c 100%);
    box-shadow:0 18px 40px rgba(86,64,166,.23);">
      <div style="display:inline-block;padding:6px 12px;border-radius:99px;
      background:rgba(255,255,255,.16);color:#fff;font-size:12px;font-weight:800;
      letter-spacing:.12em;">STREAMLIT AI DASHBOARD</div>
      <h1 style="color:#fff!important;margin:12px 0 4px;font-size:38px;">
      AI Crowd Counting</h1>
      <p style="color:#f0edff!important;margin:0;font-size:16px;">
      Smart people detection, venue occupancy and crowd distribution at a glance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.15])

with left:
    st.subheader("Upload Crowd Image")
    uploaded = st.file_uploader(
        "Choose a crowd photograph", type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        image_id = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.session_state.get("image_id") != image_id:
            st.session_state["image_id"] = image_id
            st.session_state.pop("analysis", None)

        original = Image.open(uploaded).convert("RGB")
        st.image(original, use_container_width=True)

        if st.button("ANALYZE CROWD"):
            with st.spinner("YOLO AI is detecting people..."):
                model = load_model()
                results = model.predict(
                    source=np.array(original),
                    classes=[0],
                    conf=confidence_threshold,
                    imgsz=image_size,
                    iou=iou_threshold,
                    max_det=1000,
                    augment=True,
                    verbose=False,
                )

                boxes = results[0].boxes
                count = len(boxes)
                confidence = (
                    boxes.conf.cpu().numpy() if count else np.array([])
                )
                coords = (
                    boxes.xyxy.cpu().numpy()
                    if count
                    else np.empty((0, 4))
                )
                annotated = results[0].plot()[:, :, ::-1]

                zones = {"Left": 0, "Center": 0, "Right": 0}
                width = original.width
                for x1, _y1, x2, _y2 in coords:
                    center_x = (x1 + x2) / 2
                    if center_x < width / 3:
                        zones["Left"] += 1
                    elif center_x < 2 * width / 3:
                        zones["Center"] += 1
                    else:
                        zones["Right"] += 1

                st.session_state["analysis"] = {
                    "count": count,
                    "confidence": confidence,
                    "image": annotated,
                    "zones": zones,
                }

with right:
    st.subheader("Occupancy Analysis")
    if "analysis" in st.session_state:
        data = st.session_state["analysis"]
        count = data["count"]
        occupancy = count / capacity * 100

        metric1, metric2 = st.columns(2)
        metric1.metric("TOTAL CROWD", count)
        metric2.metric("OCCUPANCY", f"{occupancy:.1f}%")

        if occupancy >= alert_threshold:
            st.error(
                f"🚨 OVERCROWDING ALERT — {count} people in a {capacity}-person "
                f"venue ({occupancy:.1f}% full). Reduce or pause entry."
            )
            density = "High"
        elif occupancy >= alert_threshold * 0.75:
            st.warning(
                f"Crowd approaching alert level: {occupancy:.1f}% full. "
                f"Alert starts at {alert_threshold}%."
            )
            density = "Medium"
        else:
            st.success("LOW CROWD")
            density = "Low"

        st.write("Crowd Capacity Usage")
        st.progress(min(occupancy / 100, 1.0))
        st.metric("Crowd Density", density)
        avg_confidence = (
            float(np.mean(data["confidence"])) * 100 if count else 0
        )
        st.metric(
            "Overall Detection Confidence",
            f"{avg_confidence:.1f}%",
            help="Average confidence across all detected people.",
        )
    else:
        st.info("Upload an image and click ANALYZE CROWD to see results.")

st.markdown("---")
st.subheader("AI Person Detection")
if "analysis" in st.session_state:
    st.image(
        st.session_state["analysis"]["image"],
        caption="YOLOv8 - Detected People",
        use_container_width=True,
    )
else:
    st.info("Your AI-processed image will appear here.")

st.markdown("---")
st.subheader("Crowd Analytics")
if "analysis" in st.session_state:
    data = st.session_state["analysis"]
    graph1, graph2 = st.columns(2)

    with graph1:
        st.write("People Distribution by Zone")
        for zone, people in data["zones"].items():
            st.write(f"**{zone}: {people} people**")
            st.progress(people / max(count, 1))

    with graph2:
        st.write("Detection Confidence Distribution")
        if len(data["confidence"]):
            confidence_bins = [
                ("0–20%", 0.0, 0.2),
                ("20–40%", 0.2, 0.4),
                ("40–60%", 0.4, 0.6),
                ("60–80%", 0.6, 0.8),
                ("80–100%", 0.8, 1.01),
            ]
            bin_counts = []
            for label, lower, upper in confidence_bins:
                detections = sum(
                    lower <= float(score) < upper for score in data["confidence"]
                )
                bin_counts.append(detections)

            chart_width, chart_height = 560, 280
            chart_left, chart_top, chart_bottom = 52, 24, 220
            chart_plot_height = chart_bottom - chart_top
            chart_max = max(bin_counts) or 1
            chart_parts = [
                f'<svg viewBox="0 0 {chart_width} {chart_height}" '
                'role="img" aria-label="Detection counts by confidence range" '
                'style="width:100%;height:auto;font-family:Arial,sans-serif">'
            ]
            for tick in range(5):
                tick_value = round(chart_max * tick / 4)
                y = chart_bottom - chart_plot_height * tick / 4
                chart_parts.append(
                    f'<line x1="{chart_left}" y1="{y:.1f}" x2="540" y2="{y:.1f}" '
                    'stroke="#dfe5f2" stroke-width="1" />'
                    f'<text x="42" y="{y + 4:.1f}" text-anchor="end" '
                    f'font-size="12" fill="#52617b">{tick_value}</text>'
                )
            bar_width, gap = 58, 34
            for index, ((label, _lower, _upper), value) in enumerate(
                zip(confidence_bins, bin_counts)
            ):
                x = chart_left + 17 + index * (bar_width + gap)
                bar_height = chart_plot_height * value / chart_max
                y = chart_bottom - bar_height
                chart_parts.append(
                    f'<rect x="{x}" y="{y:.1f}" width="{bar_width}" '
                    f'height="{bar_height:.1f}" rx="7" fill="#7653d6" />'
                    f'<text x="{x + bar_width / 2}" y="{max(y - 7, 14):.1f}" '
                    f'text-anchor="middle" font-size="13" font-weight="700" '
                    f'fill="#25245d">{value}</text>'
                    f'<text x="{x + bar_width / 2}" y="244" text-anchor="middle" '
                    f'font-size="12" fill="#52617b">{label}</text>'
                )
            chart_parts.append("</svg>")
            st.markdown("".join(chart_parts), unsafe_allow_html=True)
            st.caption("Number of detected people in each confidence range.")
        else:
            st.info("No people detected.")

    st.markdown("---")
    st.subheader("Crowd Distribution")
    zone1, zone2, zone3 = st.columns(3)
    zone1.metric("LEFT AREA", data["zones"]["Left"])
    zone2.metric("CENTER AREA", data["zones"]["Center"])
    zone3.metric("RIGHT AREA", data["zones"]["Right"])
else:
    st.info("Graphs will appear after image analysis.")

st.markdown("---")
st.caption("AI CROWD MONITORING | YOLOv8 | PYTORCH | STREAMLIT")


# ==========================================
# VIDEO-BASED CROWD COUNTING
# ==========================================

import cv2
import tempfile
import os
import pandas as pd

st.markdown("---")
st.header("🎥 Video-Based Crowd Analysis")

st.write(
    "Upload a crowd video to detect, track and count "
    "people throughout the video."
)

video_file = st.file_uploader(
    "Upload Crowd Video",
    type=["mp4", "avi", "mov"],
    key="crowd_video"
)

if video_file is not None:

    st.video(video_file)

    frame_interval = st.slider(
        "Process every Nth frame",
        min_value=1,
        max_value=10,
        value=2,
        help="Higher values process fewer frames and run faster."
    )

    if st.button("ANALYZE CROWD VIDEO"):

        input_path = None
        output_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            ) as temp_input:
                temp_input.write(video_file.getvalue())
                input_path = temp_input.name

            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                st.error("Unable to open the uploaded video.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0 or width <= 0 or height <= 0:
                st.error("Invalid video properties.")
                st.stop()

            if total_frames > 0 and total_frames / fps > 120:
                st.error(
                    "Please upload a video shorter than 2 minutes "
                    "for this initial cloud implementation."
                )
                st.stop()

            output_path = tempfile.mktemp(suffix=".mp4")

            output_fps = max(fps / frame_interval, 1)

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                output_fps,
                (width, height)
            )

            if not writer.isOpened():
                cap.release()
                st.error("Unable to create the output video.")
                st.stop()

            model = load_model()

            frame_counts = []
            timestamps = []
            unique_ids = set()

            frame_number = 0
            processed_frames = 0

            progress = st.progress(0)
            status = st.empty()

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_number % frame_interval == 0:

                    results = model.track(
                        frame,
                        persist=True,
                        classes=[0],
                        conf=confidence_threshold,
                        imgsz=image_size,
                        iou=iou_threshold,
                        tracker="bytetrack.yaml",
                        verbose=False
                    )

                    result = results[0]
                    boxes = result.boxes

                    people_count = len(boxes)

                    if boxes.id is not None:
                        track_ids = (
                            boxes.id.int().cpu().tolist()
                        )
                        unique_ids.update(track_ids)

                    annotated_frame = result.plot()

                    writer.write(annotated_frame)

                    timestamp = frame_number / fps

                    frame_counts.append(people_count)
                    timestamps.append(round(timestamp, 2))

                    processed_frames += 1

                    if total_frames > 0:
                        progress.progress(
                            min(frame_number / total_frames, 1.0)
                        )

                    status.write(
                        f"Processing frame {frame_number} | "
                        f"People detected: {people_count}"
                    )

                frame_number += 1

            cap.release()
            writer.release()

            progress.progress(1.0)
            status.success("Video analysis completed!")

            if not frame_counts:
                st.warning("No frames were processed.")
                st.stop()

            # Crowd statistics
            peak_count = max(frame_counts)
            average_count = sum(frame_counts) / len(frame_counts)
            final_count = frame_counts[-1]

            st.subheader("📊 Video Crowd Statistics")

            col1, col2 = st.columns(2)
            col3, col4 = st.columns(2)

            col1.metric("Peak Crowd", peak_count)
            col2.metric("Average Crowd", f"{average_count:.1f}")
            col3.metric("Final Frame Count", final_count)
            col4.metric("Unique Tracked IDs", len(unique_ids))

            # Occupancy analysis
            occupancy = final_count / capacity * 100

            st.subheader("Venue Occupancy")

            st.metric(
                "Final Frame Occupancy",
                f"{occupancy:.1f}%"
            )

            st.progress(min(occupancy / 100, 1.0))

            if occupancy >= alert_threshold:
                st.error("🚨 OVERCROWDING ALERT!")
            else:
                st.success("Venue is below the alert threshold.")

            # Crowd variation graph
            st.subheader("📈 Crowd Variation Over Time")

            chart_data = pd.DataFrame({
                "Time (seconds)": timestamps,
                "People": frame_counts
            })

            st.line_chart(
                chart_data.set_index("Time (seconds)")
            )

            # Processed video
            if os.path.exists(output_path):
                with open(output_path, "rb") as output:
                    processed_video = output.read()

                st.subheader("🎬 Processed Crowd Video")

                st.video(processed_video)

                st.download_button(
                    "⬇️ Download Processed Video",
                    data=processed_video,
                    file_name="crowd_analysis.mp4",
                    mime="video/mp4"
                )

            # Download report
            report = chart_data.to_csv(index=False)

            st.download_button(
                "⬇️ Download Crowd Analysis CSV",
                data=report,
                file_name="crowd_analysis_report.csv",
                mime="text/csv"
            )

            st.success("Crowd analysis report generated!")

        except Exception as e:
            st.error(f"Video processing error: {e}")

        finally:
            if 'cap' in locals():
                cap.release()

            if 'writer' in locals():
                writer.release()

            for path in [input_path, output_path]:
                if path and os.path.exists(path):
                    os.remove(path)

