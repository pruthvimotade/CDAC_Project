"""Review GPU survey exports without loading inference models."""
import io
import json
import zipfile
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CDAC | Road survey",layout="wide")
st.title("Roadside asset survey")
st.caption("C-DAC   /   Dashcam inventory")
upload=st.file_uploader("Open a processed survey ZIP",type="zip")
if upload is None:
    st.info("Choose the results archive from the GPU survey to review detections and GPS.")
    st.stop()

def show(archive):
    def read(name,limit=8):
        if archive.getinfo(name).file_size>limit*1024*1024:
            raise ValueError("File size exceeds the viewer limit.")
        return archive.read(name)
    stats=json.loads(read("timing.json"))
    rows=pd.read_csv(io.BytesIO(read("candidates.csv")))
    st.caption(f"{int(stats['frames']):,} frames · {float(stats['seconds']):.1f} seconds processing · {float(stats['processing_fps']):.1f} FPS")
    for column,label in zip(st.columns(4),["Light Pole","Guardrail","Zebra Crossing","Speed Breaker"]):
        column.metric(label,int((rows.class_name==label).sum()))
    st.caption("Counts show candidates awaiting review. A physical asset can appear more than once.")
    left,right=st.columns([2,1])
    with left:
        st.video(read("roadside_annotated.mp4",180))
    with right:
        if "route.csv" in archive.namelist():
            points=pd.read_csv(io.BytesIO(read("route.csv")))
            st.map(points[["latitude","longitude"]].dropna(),color="#129287",size=7)
        else:
            st.info("This survey has no GPS points.")
    if not rows.empty:
        with st.expander("Review evidence",expanded=True):
            i=st.selectbox("Candidate",rows.index.tolist(),format_func=lambda n:f"{rows.loc[n,'candidate_id']} · {rows.loc[n,'class_name']} · {rows.loc[n,'best_time_s']:.1f} s")
            row=rows.loc[i]
            if row.evidence_path in archive.namelist():
                st.image(read(row.evidence_path),caption=f"Confidence {row.detection_confidence:.1%} · {int(row.tracked_frames)} tracked frames")
    for name in archive.namelist():
        if name.startswith("rail-") and name.endswith(".jpg"):
            st.image(read(name),caption="Guardrail mask preview")
            break
    st.dataframe(rows,hide_index=True)
    st.download_button("Download candidate CSV",read("candidates.csv"),"candidates.csv")
try:
    with zipfile.ZipFile(upload) as archive:
        show(archive)
except (ValueError,TypeError,KeyError,AttributeError,zipfile.BadZipFile,RuntimeError,OSError):
    st.error("Choose a complete CDAC GPU survey export containing the annotated MP4, timing and candidate files.")
