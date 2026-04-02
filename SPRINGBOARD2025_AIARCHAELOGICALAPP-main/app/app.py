# app.py (Final merged version — preserves original appearance + Image/Video Detection,
# Geo-Mapping, Change Detection, Summary Dashboard, and Archaeologist Chatbot)
import streamlit as st
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from io import BytesIO
import base64
import zipfile
from PIL import Image

# Optional generative AI import (keep commented if you don't use LLM backend)
# import google.generativeai as genai

# Ensure imports work when running from app root
sys.path.append(str(Path(__file__).parent))

# ---- Imports from your utils (ensure these exist) ----
from utils.detection_utils import DetectionManager
from utils.ui_utils import (
    apply_custom_css,
    setup_sidebar_navigation,
    create_detection_charts,
    create_summary_text,
    generate_pdf_report,
    display_metrics,
)

# Page config
st.set_page_config(
    page_title="HeritageLens AI",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS (keeps the "good appearance" from your original app)
apply_custom_css()

# -------------------------
# Session state initialization
# -------------------------
if 'detection_manager' not in st.session_state:
    st.session_state.detection_manager = DetectionManager()

if 'detection_results' not in st.session_state:
    st.session_state.detection_results = []

if 'video_detection_active' not in st.session_state:
    st.session_state.video_detection_active = False

if 'last_image_metadata' not in st.session_state:
    st.session_state.last_image_metadata = []  # list of metadata dicts

if 'last_video_metadata' not in st.session_state:
    st.session_state.last_video_metadata = []  # list of metadata dicts (per-frame)

# -------------------------
# Utility helpers for app
# -------------------------
def pil_from_bytes(uploaded_file):
    """Return PIL Image (RGB) from uploaded file-like object or bytes."""
    img = Image.open(uploaded_file).convert("RGB")
    return img

def numpy_bgr_from_pil(pil_img):
    """Convert PIL RGB image to OpenCV BGR numpy array."""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def download_bytes(data: bytes, filename: str, mime: str = "application/octet-stream"):
    """Provide a download link for a bytes object in the browser."""
    b64 = base64.b64encode(data).decode()
    href = f'<a href="data:{mime};base64,{b64}" download="{filename}">Download {filename}</a>'
    st.markdown(href, unsafe_allow_html=True)

def zip_and_download(files: dict, zip_name="results.zip"):
    # files: dict filename->bytes
    bio = BytesIO()
    with zipfile.ZipFile(bio, mode="w") as z:
        for fname, b in files.items():
            z.writestr(fname, b)
    bio.seek(0)
    download_bytes(bio.read(), zip_name, mime="application/zip")

# -------------------------
# Sidebar and navigation
# -------------------------
# setup_sidebar_navigation should render sidebar and return which page is selected.
selected = setup_sidebar_navigation()

# -------------------------
# HOME (preserve original "good appearance" UI)
# -------------------------
if selected == "Home":
    st.markdown("""
    <div class="main-header">
        <h1>🏛️ HeritageLens AI</h1>
        <p>Discover Heritage Through AI</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h3>🌟 Welcome to HeritageLens AI</h3>
        <p>HeritageLens AI is an innovative application that uses cutting-edge YOLOv11 deep learning technology 
        to automatically detect and analyze heritage sites, archaeological structures, and cultural landmarks 
        in images and videos. Whether you're an archaeologist, historian, educator, or heritage enthusiast, 
        our AI-powered tool helps you identify and understand cultural heritage with unprecedented accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🚀 How to Use This App")
    st.markdown("""
    <div class="info-card">
        <h4>📱 Navigation</h4>
        <p>Use the sidebar on the left to navigate between different sections:</p>
        <ul>
            <li><strong>🏠 Home</strong> - This welcome page with app overview</li>
            <li><strong>📸 Image Detection</strong> - Upload and analyze images for heritage objects</li>
            <li><strong>🎥 Video Detection</strong> - Analyze videos or YouTube links with real-time detection</li>
            <li><strong>📊 Summary Dashboard</strong> - View comprehensive analysis and statistics</li>
            <li><strong>🗺️ Geo-Mapping</strong> - Visualize detections with GPS on a map</li>
            <li><strong>🔁 Change Detection</strong> - Compare before/after images</li>
            <li><strong>🗣️ Archaeologist Chatbot</strong> - Ask domain questions and include uploaded images</li>
            <li><strong>📚 Learn About Heritage</strong> - Educational content and class descriptions</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🎯 Key Features")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>📸 Image Detection</h4>
            <p>Upload single or multiple images to detect heritage objects with bounding boxes and confidence scores.</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="info-card">
            <h4>🎥 Video Analysis</h4>
            <p>Analyze local videos or YouTube links with frame sampling and comprehensive summaries.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>📊 Interactive Dashboard</h4>
            <p>View detailed statistics, charts, and visual summaries of your detection results.</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="info-card">
            <h4>📚 Educational Content</h4>
            <p>Learn about different heritage classes and their cultural significance.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## 🏺 Heritage Classes Detected")
    classes_data = [
        {
            "name": "Stones / Stone Pillars / Stone Structures",
            "description": "Ancient stone constructions, pillars, and architectural elements",
            "icon": "🗿"
        },
        {
            "name": "Crops / Farmland", 
            "description": "Agricultural landscapes and farming areas",
            "icon": "🌾"
        },
        {
            "name": "Non-archaeological",
            "description": "Natural landscapes like deserts, water bodies, and mountains",
            "icon": "🏔️"
        },
        {
            "name": "Heritage Sites",
            "description": "Temples, palaces, forts, museums, and cultural monuments",
            "icon": "🏛️"
        }
    ]

    for i, class_info in enumerate(classes_data):
        c1, c2 = st.columns([1, 4])
        with c1:
            st.markdown(f"<h2>{class_info['icon']}</h2>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="info-card">
                <h4>{class_info['name']}</h4>
                <p>{class_info['description']}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("## 🎯 Getting Started")
    st.markdown("""
    <div class="info-card">
        <h4>Ready to explore heritage through AI?</h4>
        <ol>
            <li><strong>Image Detection:</strong> Navigate to the Image Detection page and upload your photos</li>
            <li><strong>Video Analysis:</strong> Use the Video Detection page for local videos or YouTube links</li>
            <li><strong>Geo-Mapping:</strong> Upload images with EXIF GPS to visualize detections on a map</li>
            <li><strong>Change Detection:</strong> Compare before/after images to reveal changes</li>
            <li><strong>Archaeologist Chatbot:</strong> Ask questions and attach images for context</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🔬 Technology")
    st.markdown("""
    <div class="info-card">
        <h4>Powered by Advanced AI</h4>
        <p>HeritageLens AI is built on YOLOv11 (You Only Look Once version 11), one of the most advanced 
        real-time object detection models. Our custom-trained model has been specifically fine-tuned to 
        recognize heritage sites and archaeological structures with high accuracy and confidence.</p>
        
        <p><strong>Key Technologies:</strong></p>
        <ul>
            <li>YOLOv11 Deep Learning Model</li>
            <li>PyTorch Framework</li>
            <li>OpenCV for Image Processing</li>
            <li>Streamlit for Interactive UI</li>
            <li>Plotly / Matplotlib for Data Visualization</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>🏛️ HeritageLens AI - Preserving Heritage Through Technology</p>
        <p>Built with ❤️ for archaeologists, historians, and heritage enthusiasts</p>
    </div>
    """, unsafe_allow_html=True)

# -------------------------
# Image Detection Page
# -------------------------
elif selected == "Image Detection":
    st.header("📸 Image Detection")
    uploaded_files = st.file_uploader("Choose image files", type=["png","jpg","jpeg","tif","tiff","bmp"], accept_multiple_files=True)
    confidence_threshold = st.slider("Minimum confidence to keep detection", 0.0, 1.0, 0.25, 0.01)

    if uploaded_files:
        st.session_state.last_image_metadata = []
        for up in uploaded_files:
            pil = pil_from_bytes(up)
            meta = st.session_state.detection_manager.detect_with_metadata(pil, filename=up.name)
            # filter by confidence
            kept = [d for d in meta.get('detections', []) if d.get('confidence', 0) >= confidence_threshold]
            meta['detections'] = kept
            st.session_state.last_image_metadata.append(meta)

        # Display overall stats
        lists = [m['detections'] for m in st.session_state.last_image_metadata]
        stats = st.session_state.detection_manager.get_class_statistics(lists)
        display_metrics(stats)
        st.markdown("**Summary**")
        st.info(create_summary_text(stats))

        # Visualizations
        create_detection_charts(stats)

        # Show detected images with expanders
        for meta in st.session_state.last_image_metadata:
            st.subheader(f"File: {meta.get('filename', 'unknown')}")
            annotated = meta.get('annotated_image')
            if annotated is not None:
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, width=800, caption=meta.get('filename'))
            else:
                st.warning("No annotated image available for this file.")

            if meta.get('detections'):
                df_rows = []
                for d in meta['detections']:
                    df_rows.append({
                        'class': d.get('class_name'),
                        'confidence': d.get('confidence'),
                        'bbox': d.get('bbox')
                    })
                st.table(df_rows)
            else:
                st.write("No detections above threshold in this image.")

        # Export buttons for images
        if st.button("Export CSV & GeoJSON for images"):
            csv_path = "detections_images.csv"
            geojson_path = "detections_images.geojson"
            st.session_state.detection_manager.export_detections_csv(st.session_state.last_image_metadata, csv_path)
            st.session_state.detection_manager.export_detections_geojson(st.session_state.last_image_metadata, geojson_path)
            with open(csv_path, "rb") as f:
                download_bytes(f.read(), csv_path, "text/csv")
            with open(geojson_path, "rb") as f:
                download_bytes(f.read(), geojson_path, "application/geo+json")

        if st.button("Download ZIP of annotated images"):
            files = {}
            for meta in st.session_state.last_image_metadata:
                annotated = meta.get('annotated_image')
                if annotated is None:
                    continue
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                buf = BytesIO()
                pil.save(buf, format="PNG")
                buf.seek(0)
                files[f"annotated_{meta['filename']}"] = buf.read()
            if files:
                zip_and_download(files, "annotated_images.zip")
            else:
                st.info("No annotated images to zip.")

# -------------------------
# Video Detection Page
# -------------------------
elif selected == "Video Detection":
    st.header("🎥 Video Detection")
    mode = st.radio("Input Source", ("Upload Local Video", "YouTube Link"))
    sample_rate = st.number_input("Frame sample rate (process every Nth frame)", min_value=1, max_value=30, value=5, step=1)

    if mode == "Upload Local Video":
        up = st.file_uploader("Upload video file (mp4,mkv,avi)", type=["mp4","mov","avi","mkv"], accept_multiple_files=False)
        if up:
            # save to temp file
            tpath = f"temp_{up.name}"
            with open(tpath, "wb") as f:
                f.write(up.getbuffer())
            st.info("Processing video — this may take some time depending on length.")
            video_meta = st.session_state.detection_manager.process_video_file(tpath, sample_rate=sample_rate)
            st.session_state.last_video_metadata = video_meta
            # aggregate
            lists = [m.get('detections', []) for m in video_meta]
            stats = st.session_state.detection_manager.get_class_statistics(lists)
            display_metrics(stats)
            st.markdown("**Video Summary**")
            st.info(create_summary_text(stats, duration=len(video_meta)/(30 if len(video_meta)>0 else 1)))
            create_detection_charts(stats)

            # sample frames thumbnails
            st.subheader("Sample Annotated Frames")
            cols = st.columns(3)
            for i, meta in enumerate(video_meta[:9]):
                frame_idx = meta.get('frame_idx', 0)
                cap = cv2.VideoCapture(tpath)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    annotated = st.session_state.detection_manager.draw_detections(frame, meta.get('detections', []))
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    cols[i%3].image(rgb, width=350, caption=f"Frame {frame_idx}")
            # export CSV
            if st.button("Export CSV & GeoJSON for video detections"):
                csv_path = "detections_video.csv"
                geojson_path = "detections_video.geojson"
                st.session_state.detection_manager.export_detections_csv(video_meta, csv_path)
                st.session_state.detection_manager.export_detections_geojson(video_meta, geojson_path)
                with open(csv_path, "rb") as f:
                    download_bytes(f.read(), csv_path, "text/csv")
                with open(geojson_path, "rb") as f:
                    download_bytes(f.read(), geojson_path, "application/geo+json")
            if st.button("Download annotated frames (zip)"):
                files = {}
                cap = cv2.VideoCapture(tpath)
                for meta in video_meta:
                    fi = meta.get('frame_idx', 0)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        continue
                    ann = st.session_state.detection_manager.draw_detections(frame, meta.get('detections', []))
                    pil = Image.fromarray(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB))
                    buf = BytesIO(); pil.save(buf, format="PNG"); buf.seek(0)
                    files[f"frame_{fi}.png"] = buf.read()
                cap.release()
                if files:
                    zip_and_download(files, "annotated_frames.zip")
                else:
                    st.info("No frames available to zip.")
    else:
        url = st.text_input("YouTube video URL (note: downloading & processing from YouTube is environment-dependent)")
        if url:
            st.warning("YouTube processing requires server-side download and is not implemented in this minimal build. Add youtube-dl/yt-dlp and adapt code if you need it.")

# -------------------------
# Summary Dashboard
# -------------------------
elif selected == "Summary Dashboard":
    st.header("📊 Summary Dashboard")
    # merge image + video metadata
    combined = []
    combined.extend(st.session_state.last_image_metadata or [])
    combined.extend(st.session_state.last_video_metadata or [])
    lists = [m.get('detections', []) for m in combined]
    stats = st.session_state.detection_manager.get_class_statistics(lists)
    display_metrics(stats)
    st.markdown("**Overview**")
    st.info(create_summary_text(stats))
    create_detection_charts(stats)
    if combined:
        if st.button("Export combined CSV & GeoJSON"):
            st.session_state.detection_manager.export_detections_csv(combined, "detections_combined.csv")
            st.session_state.detection_manager.export_detections_geojson(combined, "detections_combined.geojson")
            with open("detections_combined.csv","rb") as f:
                download_bytes(f.read(), "detections_combined.csv", "text/csv")
            with open("detections_combined.geojson","rb") as f:
                download_bytes(f.read(), "detections_combined.geojson", "application/geo+json")
    else:
        st.info("No detection results available yet. Run image or video detection first.")

# -------------------------
# Geo-Mapping page
# -------------------------
elif selected == "Geo-Mapping":
    st.header("🗺️ Geo-Mapping of Detections")
    st.markdown("Upload images with GPS EXIF (from drones or cameras). Detections with GPS will be shown on an interactive map.")
    up = st.file_uploader("Upload image files (with EXIF GPS recommended)", type=["jpg","jpeg","png","tif","tiff"], accept_multiple_files=True)
    if up:
        metas = []
        for f in up:
            pil = pil_from_bytes(f)
            meta = st.session_state.detection_manager.detect_with_metadata(pil, filename=f.name)
            metas.append(meta)
        # show table of which images had GPS
        gps_info = [{"filename":m.get('filename'), "gps": m.get('gps')} for m in metas]
        st.table(gps_info)
        # create map using folium if available
        try:
            import folium
            from streamlit_folium import st_folium
            # attempt to center map on mean coords if present
            coords = [m.get('gps') for m in metas if m.get('gps')]
            if coords:
                mean_lat = sum([c[0] for c in coords])/len(coords)
                mean_lon = sum([c[1] for c in coords])/len(coords)
                m = folium.Map(location=[mean_lat, mean_lon], zoom_start=13)
            else:
                m = folium.Map(location=[20,78], zoom_start=5)
            for meta in metas:
                gps = meta.get('gps')
                if not gps:
                    continue
                lat, lon = gps
                popup_html = f"<b>{meta.get('filename')}</b><br>{len(meta.get('detections', []))} detections"
                folium.Marker(location=[lat, lon], popup=popup_html).add_to(m)
            st_folium(m, width=900, height=500)
        except Exception:
            st.error("Folium or streamlit-folium not installed. Install them to view interactive maps.")
        # export geojson/csv
        if st.button("Export CSV & GeoJSON for map"):
            st.session_state.detection_manager.export_detections_csv(metas, "map_detections.csv")
            st.session_state.detection_manager.export_detections_geojson(metas, "map_detections.geojson")
            with open("map_detections.csv","rb") as f: download_bytes(f.read(),"map_detections.csv","text/csv")
            with open("map_detections.geojson","rb") as f: download_bytes(f.read(),"map_detections.geojson","application/geo+json")

# -------------------------
# Change Detection page
# -------------------------
elif selected == "Change Detection":
    st.header("🔁 Change Detection (Before / After)")
    col1, col2 = st.columns(2)
    with col1:
        before = st.file_uploader("Upload BEFORE image", type=["png","jpg","jpeg","tif","tiff"], key="change_before")
    with col2:
        after = st.file_uploader("Upload AFTER image", type=["png","jpg","jpeg","tif","tiff"], key="change_after")
    if before and after:
        pil_b = pil_from_bytes(before); pil_a = pil_from_bytes(after)
        b = numpy_bgr_from_pil(pil_b); a = numpy_bgr_from_pil(pil_a)
        # call your detection_manager.change_detection which should return dict with overlay, diff_mask, change_percent
        res = st.session_state.detection_manager.change_detection(b, a)
        change_pct = res.get('change_percent', 0.0)
        st.metric("Change Percentage", f"{change_pct:.2f}%")
        # show overlay (assumes overlay is BGR)
        overlay = res.get('overlay')
        if overlay is not None:
            overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            st.image(overlay_rgb, width=800, caption="After image with change overlay (red)")
        else:
            st.warning("Overlay image not generated by change_detection.")
        # show diff mask if present
        mask = res.get('diff_mask')
        if mask is not None:
            pil_mask = Image.fromarray(mask)
            buf = BytesIO(); pil_mask.save(buf, format="PNG"); buf.seek(0)
            download_bytes(buf.read(), "diff_mask.png", "image/png")
        if st.button("Download overlay image"):
            if overlay is not None:
                pil_ov = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
                bbuf = BytesIO(); pil_ov.save(bbuf, format="PNG"); bbuf.seek(0)
                download_bytes(bbuf.read(), "overlay.png", "image/png")
            else:
                st.info("No overlay to download.")

# -------------------------
# Archaeologist Chatbot page
# -------------------------
elif selected == "Archaeologist Chatbot":
    st.header("🗣️ Archaeologist Chatbot")

    # conversation history
    if 'bot_history' not in st.session_state:
        st.session_state.bot_history = []  # list of (speaker, text)

    st.markdown("Ask questions about the site, upload an image for context, or both.")

    # optional image input
    up_img = st.file_uploader("Upload an image to include in the context (optional)", type=["png","jpg","jpeg","tif","tiff"], key="bot_image")
    image_detections_summary = None
    if up_img:
        pil = pil_from_bytes(up_img)
        meta = st.session_state.detection_manager.detect_with_metadata(pil, filename=up_img.name)
        # store last image metadata for other pages too
        st.session_state.last_image_metadata = [meta]
        dets = meta.get('detections', [])
        if dets:
            lines = []
            for d in dets:
                lines.append(f"{d.get('class_name')} (conf={d.get('confidence'):.2f}) bbox={d.get('bbox')}")
            image_detections_summary = "\n".join(lines)
        else:
            image_detections_summary = "No confident detections found."

    # user text input
    user_input = st.text_input("Your question for the archaeologist bot:", key="bot_input")

    st.markdown("**Bot backend**: This example uses a placeholder reply. Configure an LLM backend (e.g., Google Generative AI, OpenAI) and update code to call it for richer answers.")

    if st.button("Send"):
        if not user_input and not up_img:
            st.warning("Please ask a question or upload an image.")
        else:
            context_parts = []
            if image_detections_summary:
                context_parts.append("Image detections:\n" + image_detections_summary)
            else:
                context_parts.append("No image provided.")
            context_parts.append(f"User question: {user_input or 'No question provided.'}")
            prompt = "\n\n".join(context_parts)

            # ---- Placeholder handler (replace with LLM API call) ----
            # Example sketch for genai:
            # genai.configure(api_key=os.environ.get("GENAI_KEY"))
            # resp = genai.generate_text(model="models/text-bison-001", prompt=prompt, max_output_tokens=300)
            # bot_reply = resp.text
            #
            # For now we craft a helpful, deterministic reply including detections if present.
            if image_detections_summary:
                bot_reply = (
                    f"I inspected the image and found: \n{image_detections_summary}\n\n"
                    "Initial assessment: review the highlighted bounding boxes for specific damage, construction features, or stone inscriptions. "
                    "For a deeper textual analysis (e.g., likely period, material identification, suggested conservation steps), enable an LLM backend and supply API credentials in your environment."
                )
            else:
                bot_reply = (
                    "I don't have an image. From your question: "
                    + (user_input or "No question provided.")
                    + "\n\nIf you upload an image I can include detections in my analysis. Connect an LLM backend for more comprehensive responses."
                )

            # save to history and render
            st.session_state.bot_history.append(("You", user_input or ""))
            st.session_state.bot_history.append(("Bot", bot_reply))

    # render chat history
    for speaker, text in st.session_state.bot_history:
        if speaker == "Bot":
            st.markdown(f"**Archaeologist Bot:**  \n{text}")
        else:
            st.markdown(f"**You:** {text}")

    st.markdown("---")
    st.info("Tip: Configure an LLM backend (Google Generative AI, OpenAI, etc.) and replace the placeholder to get richer, context-aware answers. Ensure API keys are set via Streamlit secrets or environment variables.")

# -------------------------
# Learn About Heritage page
# -------------------------
elif selected == "Learn About Heritage":
    st.header("📚 Learn About Heritage")
    st.markdown("Educational content and descriptions of heritage classes.")
    st.markdown("""
    **Classes detected:**  
    - Stones / Stone Pillars / Stone Structures  
    - Crops / Farmland  
    - Non-archaeological (deserts, water, mountains, etc.)  
    - Heritage Sites (temples, palaces, forts, museums)
    """)
    st.info("Use Image Detection and Video Detection to run models and learn more about specific results.")

# -------------------------
# End footer (always visible)
# -------------------------
st.markdown("---")
st.markdown("<div style='text-align:center;color:#666;padding:1rem'>HeritageLens AI — enhanced with Geo-Mapping, Change Detection, and Archaeologist Chatbot</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    print("Use: streamlit run app.py")
    sys.exit(1)
