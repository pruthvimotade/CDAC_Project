from __future__ import annotations

import shutil
from base64 import b64encode
from dataclasses import dataclass, field
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZipFile

import streamlit as st

from config.config import (
    CLASS_NAMES,
    DEFAULT_CONFIDENCE,
    DEFAULT_INFERENCE_SIZE,
    INFERENCE_SIZES,
    PROJECT_DIR,
)
from src.inventory import CandidateReview, inventory_csv, inventory_status_counts
from src.video_processor import VideoResult, make_video_preview, process_video

if TYPE_CHECKING:
    from streamlit.runtime.uploaded_file_manager import UploadedFile


@dataclass
class SurveyRun:
    source_id: str
    source_name: str
    directory: TemporaryDirectory
    confidence: float
    result: VideoResult
    reviews: dict[str, CandidateReview] = field(default_factory=dict)


def show_dashboard() -> None:
    assets = PROJECT_DIR / "assets"
    st.html(assets / "dashboard.css")
    photo = assets / "dashboard-highway.jpg"
    photo_style = ""
    if photo.is_file():
        encoded = b64encode(photo.read_bytes()).decode("ascii")
        photo_style = f' style="--road-photo: url(data:image/jpeg;base64,{encoded})"'

    classes = "".join(f"<li>{escape(name)}</li>" for name in CLASS_NAMES.values())
    st.html(
        f"""
        <header class="survey-hero"{photo_style}>
            <h1>Dashcam Object Detection</h1>
            <p>Detect and track road assets in dashcam video.</p>
            <ul aria-label="Supported asset classes">{classes}</ul>
        </header>
        """
    )


def stage_video(uploaded: UploadedFile, directory: Path) -> Path:
    input_path = directory / f"source{Path(uploaded.name).suffix.lower()}"
    try:
        uploaded.seek(0)
        with input_path.open("wb") as file:
            shutil.copyfileobj(uploaded, file, length=1024 * 1024)
    finally:
        uploaded.seek(0)
    return input_path


def run_survey(
    uploaded: UploadedFile, confidence: float, image_size: int = DEFAULT_INFERENCE_SIZE
) -> SurveyRun:
    directory = TemporaryDirectory(prefix="roadside-survey-")
    run_path = Path(directory.name)
    progress = st.progress(0)
    status = st.empty()
    status.write("Preparing video…")

    def update_progress(processed: int, total: int) -> None:
        if processed != total and processed != 1 and processed % max(10, total // 100):
            return
        if total > 0:
            progress.progress(min(processed / total, 1.0))
            status.write(f"Processed {processed:,} of {total:,} frames")
        else:
            status.write(f"Processed {processed:,} frames")

    try:
        input_path = stage_video(uploaded, run_path)
        result = process_video(
            input_path,
            run_path,
            confidence=confidence,
            image_size=image_size,
            progress=update_progress,
        )
        input_path.unlink(missing_ok=True)
    except Exception:
        directory.cleanup()
        raise
    finally:
        progress.empty()
        status.empty()

    return SurveyRun(uploaded.file_id, uploaded.name, directory, confidence, result)


def show_source_preview(uploaded: UploadedFile, requested: bool) -> None:
    if requested:
        st.session_state.pop("source_preview", None)
        try:
            with st.spinner("Making a browser-compatible preview…"):
                with TemporaryDirectory(prefix="roadside-preview-") as directory:
                    source = stage_video(uploaded, Path(directory))
                    preview_path = Path(directory) / "preview.mp4"
                    make_video_preview(source, preview_path)
                    st.session_state.source_preview = (uploaded.file_id, preview_path.read_bytes())
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not preview this video. {error}")

    preview = st.session_state.get("source_preview")
    if preview is not None and preview[0] == uploaded.file_id:
        st.video(preview[1], format="video/mp4")


def inventory_bundle(run: SurveyRun, contents: str, confirmed_ids: set[str]) -> bytes:
    with BytesIO() as output:
        with ZipFile(output, "w") as archive:
            archive.writestr("roadside_inventory.csv", contents)
            for candidate in run.result.candidates:
                if candidate.candidate_id in confirmed_ids:
                    archive.write(candidate.evidence_path, f"evidence/{candidate.evidence_path.name}")
        return output.getvalue()


@st.fragment
def show_video_preview(run: SurveyRun) -> None:
    path = run.result.annotated_path
    preview_default = path.stat().st_size <= 64 * 1024 * 1024
    if st.checkbox("Show annotated video", value=preview_default):
        st.video(str(path))

    st.download_button(
        "Download annotated video",
        lambda: run.result.annotated_path.read_bytes(),
        "roadside_annotated.mp4",
        "video/mp4",
        on_click="ignore",
    )


@st.fragment
def show_review(run: SurveyRun) -> None:
    st.subheader("Review asset candidates")
    candidates = {candidate.candidate_id: candidate for candidate in run.result.candidates}
    run_id = Path(run.directory.name).name

    if candidates:
        candidate_id = st.selectbox(
            "Candidate",
            options=list(candidates),
            format_func=lambda key: (
                f"{key} · {candidates[key].class_name} · {candidates[key].best_time_s:.1f} s"
            ),
            key=f"survey-candidate-{run_id}",
        )
        candidate = candidates[candidate_id]
        saved = run.reviews.get(candidate_id, CandidateReview())
        class_names = list(CLASS_NAMES.values())
        decisions = {
            "pending": "Pending review",
            "confirmed": "Confirmed",
            "duplicate": "Exclude as duplicate",
            "false positive": "Exclude as false positive",
            "excluded": "Exclude",
        }
        saved_decision = saved.status
        if saved.status == "excluded" and saved.reason in {"duplicate", "false positive"}:
            saved_decision = saved.reason

        evidence, controls = st.columns([3, 2])
        evidence.image(
            str(candidate.evidence_path),
            caption=(
                f"{candidate.best_time_s:.1f} s · model score {candidate.confidence:.0%} "
                f"· {candidate.hits} tracked frames"
            ),
        )
        if candidate.hits == 1:
            evidence.caption("Seen in one tracked frame. Check the evidence before confirming.")

        with controls, st.form(f"survey-review-{run_id}-{candidate_id}"):
            class_name = st.selectbox(
                "Infrastructure",
                class_names,
                index=class_names.index(saved.class_name or candidate.class_name),
            )
            decision = st.selectbox(
                "Review decision",
                options=list(decisions),
                index=list(decisions).index(saved_decision),
                format_func=decisions.__getitem__,
            )
            if st.form_submit_button("Save review", type="primary"):
                is_exclusion = decision in {"duplicate", "false positive", "excluded"}
                run.reviews[candidate_id] = CandidateReview(
                    status="excluded" if is_exclusion else decision,
                    class_name=class_name,
                    reason=decision if decision in {"duplicate", "false positive"} else "",
                )
                st.success("Review saved.")
    else:
        st.info("No assets were tracked in this video.")

    csv_contents = inventory_csv(run.result.candidates, run.reviews, confirmed_only=True)
    confirmed_ids = {candidate_id for candidate_id, review in run.reviews.items() if review.status == "confirmed"}
    st.download_button(
        "Download confirmed inventory",
        csv_contents,
        "roadside_inventory.csv",
        "text/csv",
        on_click="ignore",
    )
    st.download_button(
        "Download candidate audit",
        inventory_csv(run.result.candidates, run.reviews),
        "roadside_candidates.csv",
        "text/csv",
        on_click="ignore",
    )
    st.download_button(
        "Download inventory with evidence",
        lambda: inventory_bundle(run, csv_contents, confirmed_ids),
        "roadside_inventory_evidence.zip",
        "application/zip",
        on_click="ignore",
        disabled=not confirmed_ids,
    )

    counts = inventory_status_counts(run.result.candidates, run.reviews)
    st.subheader("Object counts")
    st.dataframe(
        [
            {
                "Object": name,
                "Tracked candidates": sum(counts[name].values()),
                "Confirmed": counts[name]["confirmed"],
                "Needs review": counts[name]["pending"],
                "Excluded": counts[name]["excluded"],
            }
            for name in CLASS_NAMES.values()
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("A candidate can be a repeat sighting. Confirmed counts reflect the review.")


def show_video_detection() -> None:
    run = st.session_state.get("survey_run")
    with st.container(border=True):
        st.subheader("Dashcam video survey")
        uploaded = st.file_uploader("Road video", type=["mp4", "avi", "mov", "mkv"])
        with st.expander("Advanced detection settings"):
            image_size = st.selectbox(
                "Model input size",
                INFERENCE_SIZES,
                index=INFERENCE_SIZES.index(DEFAULT_INFERENCE_SIZE),
                format_func={640: "640 px · Standard", 960: "960 px · Far-side poles (slower)"}.__getitem__,
                help="Use 960 px for distant poles. It takes longer and may miss more speed breakers.",
            )
            confidence = st.slider(
                "Detection confidence threshold", 0.10, 0.90, DEFAULT_CONFIDENCE, 0.05
            )
            st.caption(
                "A higher threshold filters out weaker boxes before tracking and can miss distant assets."
            )

        if uploaded is not None:
            if run is not None and run.source_id != uploaded.file_id:
                st.session_state.pop("survey_run", None)
                run = None

            detect, preview = st.columns(2)
            run_requested = detect.button("Run detection and tracking", type="primary", width="stretch")
            preview_requested = preview.button("Preview first 8 seconds", width="stretch")
            show_source_preview(uploaded, preview_requested)
            if run_requested:
                try:
                    run = run_survey(uploaded, confidence, image_size)
                    st.session_state.survey_run = run
                except Exception as error:
                    st.error(f"Video processing failed. {error}")

    if run is not None:
        st.subheader("Survey results")
        st.caption(
            f"{run.source_name} · {run.result.frames_processed:,} frames analysed "
            f"· {run.result.fps:.2f} source fps · {run.result.image_size} px model input "
            f"· threshold {run.confidence:.2f}"
        )
        show_video_preview(run)
        show_review(run)


def main() -> None:
    st.set_page_config(page_title="Dashcam Object Detection", layout="wide")
    show_dashboard()
    show_video_detection()


if __name__ == "__main__":
    main()
