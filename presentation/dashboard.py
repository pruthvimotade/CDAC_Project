"""Community Cloud entry point. Keep the lightweight archive viewer available."""
import os
import runpy
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
st.set_page_config(page_title="CDAC | Dashcam Object Detection", layout="wide")
mode = st.radio("Survey mode", ["Upload video", "Open survey ZIP"], horizontal=True,
                label_visibility="collapsed")
if mode == "Open survey ZIP":
    st.title("Review a saved survey")
    runpy.run_path(str(HERE / "archive_viewer.py"))
else:
    from app import show_dashboard, show_video_detection
    show_dashboard()
    st.caption("Free CPU processing · Start with a short clip. The survey checks every frame. "
               "Use footage you can share with this hosted app.")
    show_video_detection()
