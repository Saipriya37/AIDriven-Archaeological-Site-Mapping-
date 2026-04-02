# 6_Change_Detection.py
# Place this file in app/pages/ (Streamlit multipage). Assumes images at app/data/images/
# and mapping at app/data/dataset_pairs.csv. No sidebar settings and no notes/footer.

import streamlit as st
from pathlib import Path
import numpy as np
from typing import List, Dict, Optional
from PIL import Image
import io
import cv2
import pandas as pd
import re

# ---- Page config ----
st.set_page_config(page_title="Change Detection", layout="wide")

# ---- Resolve project base and dataset paths ----
BASE = Path(__file__).resolve().parents[1]  # app/
IMAGES_FOLDER = BASE / "data" / "images"
CSV_PATH = BASE / "data" / "dataset_pairs.csv"

# -------------------------
# I/O helpers
# -------------------------
def read_candidates(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]

def load_mapping(csv_path: Path) -> Dict[str, Dict]:
    mapping = {}
    if not csv_path.exists():
        return mapping
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return mapping
    for _, row in df.iterrows():
        a = str(row['filename_upload']).strip()
        b = str(row['filename_pair']).strip()
        meta = {k: (str(v) if pd.notna(v) else "") for k,v in row.items() if k not in ('filename_upload','filename_pair')}
        mapping[a] = {"pair": b, "meta": meta}
        mapping[b] = {"pair": a, "meta": meta}
    return mapping

def load_image_from_bytes(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return np.array(img)

def robust_imread(path: Path) -> Optional[np.ndarray]:
    try:
        arr = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise Exception("cv2 failed to read")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        try:
            return np.array(Image.open(path).convert("RGB"))
        except Exception:
            return None

# -------------------------
# Matching & diffing
# -------------------------
def compute_orb_score(img1_gray: np.ndarray, img2_gray: np.ndarray, nfeatures: int = 1000):
    orb = cv2.ORB_create(nfeatures)
    kp1, des1 = orb.detectAndCompute(img1_gray, None)
    kp2, des2 = orb.detectAndCompute(img2_gray, None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return 0.0, kp1, kp2, []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        matches = bf.knnMatch(des1, des2, k=2)
    except Exception:
        return 0.0, kp1, kp2, []
    good = []
    for m_n in matches:
        if len(m_n) != 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)
    denom = max(1, min(len(kp1), len(kp2)))
    score = len(good) / denom
    return score, kp1, kp2, good

def template_score(img1_gray: np.ndarray, img2_gray: np.ndarray, resize_to=(400,400)):
    try:
        a = cv2.resize(img1_gray, resize_to)
        b = cv2.resize(img2_gray, resize_to)
        res = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
        return float(res[0,0])
    except Exception:
        return 0.0

def combine_scores(orb_s: float, tmpl_s: float, w_orb: float=0.6, w_tmpl: float=0.4):
    tmpl_norm = max(0.0, (tmpl_s + 1.0) / 2.0)
    return w_orb * orb_s + w_tmpl * tmpl_norm

def align_and_diff(img_src_rgb: np.ndarray, img_tgt_rgb: np.ndarray, kp1, kp2, good_matches, fallback_resize=True):
    if not good_matches or len(good_matches) < 4:
        if fallback_resize:
            resized = cv2.resize(img_tgt_rgb, (img_src_rgb.shape[1], img_src_rgb.shape[0]))
            diff = cv2.absdiff(cv2.cvtColor(img_src_rgb, cv2.COLOR_RGB2GRAY),
                               cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY))
            return resized, diff
        return img_tgt_rgb, np.zeros((img_src_rgb.shape[0], img_src_rgb.shape[1]), dtype=np.uint8)
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1,1,2)
    H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    if H is None:
        resized = cv2.resize(img_tgt_rgb, (img_src_rgb.shape[1], img_src_rgb.shape[0]))
        diff = cv2.absdiff(cv2.cvtColor(img_src_rgb, cv2.COLOR_RGB2GRAY),
                           cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY))
        return resized, diff
    h, w = img_src_rgb.shape[:2]
    warped = cv2.warpPerspective(img_tgt_rgb, H, (w, h))
    diff = cv2.absdiff(cv2.cvtColor(img_src_rgb, cv2.COLOR_RGB2GRAY),
                       cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY))
    return warped, diff

def highlight_changes_on_image(base_rgb: np.ndarray, diff_gray: np.ndarray, threshold: int=30, morph_kernel:int=5):
    _, thresh = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((morph_kernel,morph_kernel), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    overlay = base_rgb.copy()
    overlay[cleaned > 0] = [255, 0, 0]
    blended = cv2.addWeighted(base_rgb, 0.7, overlay, 0.3, 0)
    return blended, cleaned

def infer_year_from_filename(filename: str) -> Optional[str]:
    m = re.search(r"(19|20)\d{2}", filename)
    return m.group(0) if m else None

def find_best_match(uploaded_rgb: np.ndarray, candidates_folder: Path, score_weights=(0.6,0.4), change_threshold=30):
    uploaded_gray = cv2.cvtColor(uploaded_rgb, cv2.COLOR_RGB2GRAY)
    candidates = read_candidates(candidates_folder)
    results = []
    for cand in candidates:
        cand_rgb = robust_imread(cand)
        if cand_rgb is None:
            continue
        cand_gray = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2GRAY)
        orb_s, kp1, kp2, good = compute_orb_score(uploaded_gray, cand_gray)
        tmpl_s = template_score(uploaded_gray, cand_gray)
        score = combine_scores(orb_s, tmpl_s, w_orb=score_weights[0], w_tmpl=score_weights[1])
        warped, diff = align_and_diff(uploaded_rgb, cand_rgb, kp1, kp2, good)
        highlighted, mask = highlight_changes_on_image(warped, diff, threshold=change_threshold)
        results.append({
            "path": cand,
            "score": score,
            "orb": orb_s,
            "tmpl": tmpl_s,
            "kp1": kp1,
            "kp2": kp2,
            "good": good,
            "cand_rgb": cand_rgb,
            "warped": warped,
            "diff": diff,
            "highlighted": highlighted,
            "mask": mask,
            "inferred_year": infer_year_from_filename(cand.name)
        })
    if not results:
        return []
    results_sorted = sorted(results, key=lambda r: r['score'], reverse=True)
    return results_sorted

# -------------------------
# Streamlit UI (minimal; no sidebar settings; no notes/footer)
# -------------------------
st.title("Change Detection — Old ↔ New")
st.markdown("Upload one image (old or new). The page will search the bundled dataset and return the opposite pair with change highlights.")

mapping = load_mapping(CSV_PATH)
candidates_list = read_candidates(IMAGES_FOLDER)

if not candidates_list:
    st.error(f"No images found in {IMAGES_FOLDER}. Add your dataset images and mapping CSV and refresh.")
    st.stop()

uploaded = st.file_uploader("Upload one image (old or new)", type=["jpg","jpeg","png","webp"])
if not uploaded:
    st.info("Waiting for your upload.")
    st.stop()

# Load uploaded image
uploaded_bytes = uploaded.read()
try:
    uploaded_rgb = load_image_from_bytes(uploaded_bytes)
except Exception:
    st.error("Unable to read uploaded image. Try another file.")
    st.stop()

# Default threshold (fixed; no settings)
DEFAULT_THRESHOLD = 30

with st.spinner("Searching dataset for best visual match..."):
    matches = find_best_match(uploaded_rgb, IMAGES_FOLDER, score_weights=(0.6,0.4), change_threshold=DEFAULT_THRESHOLD)

if not matches:
    st.error("No readable candidate images found in dataset.")
    st.stop()

best = matches[0]
best_fname = best['path'].name

# Prefer explicit CSV pair if present
paired_rgb = None
paired_meta = None
if best_fname in mapping:
    pair_name = mapping[best_fname]['pair']
    paired_path = IMAGES_FOLDER / pair_name
    paired_rgb = robust_imread(paired_path)
    paired_meta = mapping[best_fname]['meta']
    if paired_rgb is None:
        paired_rgb = best['cand_rgb']
else:
    paired_rgb = best['cand_rgb']

# Recompute alignment & diff for the chosen paired image
paired_gray = cv2.cvtColor(paired_rgb, cv2.COLOR_RGB2GRAY)
uploaded_gray = cv2.cvtColor(uploaded_rgb, cv2.COLOR_RGB2GRAY)
orb_s, kp1, kp2, good = compute_orb_score(uploaded_gray, paired_gray)
warped, diff = align_and_diff(uploaded_rgb, paired_rgb, kp1, kp2, good)
highlighted, mask = highlight_changes_on_image(warped, diff, threshold=DEFAULT_THRESHOLD)

# Show results (three columns)
col1, col2, col3 = st.columns([1,1,1])
with col1:
    st.subheader("Uploaded")
    st.image(uploaded_rgb, width=400)
with col2:
    st.subheader("Matched (visual search)")
    st.image(best['cand_rgb'], width=400)
    st.caption(f"Matched: {best_fname}  —  score: {best['score']:.3f}")
with col3:
    st.subheader("Paired (CSV or fallback)")
    st.image(paired_rgb, width=400)
    if paired_meta:
        st.json(paired_meta)

st.markdown("---")
left, right = st.columns(2)
with left:
    st.subheader("Aligned paired image")
    st.image(warped, width=400)
with right:
    st.subheader("Changes overlay")
    st.image(highlighted, width=400)
    st.subheader("Binary change mask")
    st.image(mask, width=400)
