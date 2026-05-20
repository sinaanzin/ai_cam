# app.py
import streamlit as st
import os, sqlite3
import pandas as pd
from PIL import Image
from backend import process_video, DB_PATH

st.set_page_config(layout="wide")
st.title("Smart Traffic Violation System")

# -------- CLEAR HISTORY --------
if st.button("🗑️ Clear History"):
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    st.success("History cleared. Upload a new video.")

# -------- VIDEO UPLOAD --------
uploaded = st.file_uploader("Upload traffic video", type=["mp4","avi","mov"])

camera_type = st.selectbox(
    "Camera Type",
    ["cctv", "dashcam"],
    help="Wrong-side detection works ONLY for CCTV"
)

allowed_direction = st.selectbox(
    "Allowed Direction (CCTV only)",
    ["down", "up"]
)

if uploaded:
    video_path = os.path.join("data", "raw_videos", uploaded.name)
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    with open(video_path, "wb") as f:
        f.write(uploaded.read())

    if st.button("▶ Run Detection"):
        with st.spinner("Processing video..."):
            df = process_video(
                video_path,
                camera_type=camera_type,
                allowed_direction=allowed_direction
            )
        st.success("Detection complete")

# -------- DASHBOARD --------
if os.path.exists(DB_PATH):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM violations ORDER BY id DESC", conn)
    conn.close()

    if not df.empty:
        for _, r in df.iterrows():
            st.subheader(f"Track {r['track_id']} | {r['violation_type']}")
            st.write("Plate:", r["plate"])
            st.write("Time:", r["timestamp"])
            if os.path.exists(r["image_path"]):
                st.image(Image.open(r["image_path"]), width=420)
    else:
        st.info("No violations detected yet.")
