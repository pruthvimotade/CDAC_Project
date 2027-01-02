from __future__ import annotations

import csv
import json
import logging
import os
import shutil
from base64 import b64encode
from collections import Counter
from dataclasses import dataclass, field
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZipFile

import cv2
import streamlit as st

from config.config import (
    CLASS_NAMES,
    DEFAULT_CONFIDENCE,
    PROJECT_DIR,
)
from src.asset_placement import MAP_ASSET_CLASSES
from src.gps import GpsSample, RoutePoint, build_route, parse_sample
from src.inventory import CandidateReview, inventory_csv, inventory_status_counts
from src.journey_map import show_journey_map
from src.observations import AssetObservation, map_observations, read_saved_candidates
from src.route_map import read_route_csv
from src.video_gps import read_video_gps
from src.survey_filters import SurveySettings
from src.video_processor import VideoResult, process_video

if TYPE_CHECKING:
    from streamlit.runtime.uploaded_file_manager import UploadedFile


@dataclass
class SurveyRun:
    source_id: str
    source_name: str
    directory: TemporaryDirectory | Path
    confidence: float
    result: VideoResult
    reviews: dict[str, CandidateReview] = field(default_factory=dict)
    route: list[RoutePoint] = field(default_factory=list)
    gps_samples: list[GpsSample] = field(default_factory=list)
    gps_source: str = ""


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
            <p>Review road assets and follow the GPS journey from one dashcam video.</p>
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


def run_survey(uploaded: UploadedFile, confidence: float,
               settings: SurveySettings = SurveySettings()) -> SurveyRun:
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
            # 640 is the project's supported default and is materially faster
            # on Streamlit's free CPU.  The advanced setting remains available
            # in the processor for deliberate high-resolution runs.
            image_size=640,
            progress=update_progress,
            settings=settings,
        )
        status.write("Reading GPS from the video…")
        try:
            samples, gps_source = read_video_gps(input_path, interval_s=1.0)
            route = build_route(samples)
        except (OSError, RuntimeError, ValueError, cv2.error):
            logging.getLogger(__name__).exception("GPS extraction did not complete for this survey.")
            samples, route, gps_source = [], [], ""
        input_path.unlink(missing_ok=True)
    except Exception:
        directory.cleanup()
        raise
    finally:
        progress.empty()
        status.empty()

    return SurveyRun(uploaded.file_id, uploaded.name, directory, confidence, result,
                     route=route, gps_samples=samples, gps_source=gps_source)


def load_saved_survey(directory: Path) -> SurveyRun:
    metadata = json.loads((directory / "survey.json").read_text(encoding="utf-8"))
    route = read_route_csv((directory / "gps" / "gps_route.csv").read_text(encoding="utf-8"))
    with (directory / "gps" / "gps_samples.csv").open(encoding="utf-8", newline="") as source:
        samples = [
            parse_sample(row["source_video"], int(row["frame_number"]), float(row["elapsed_seconds"]),
                         row["raw_text"])
            for row in csv.DictReader(source)
        ]
    annotated = directory / "roadside_annotated.mp4"
    if not annotated.is_file():
        raise FileNotFoundError("The saved annotated video is missing.")
    candidates = read_saved_candidates(directory / "asset_candidates.csv")
    result = VideoResult(annotated, candidates, {}, metadata["frames"], metadata["fps"], metadata["image_size"])
    return SurveyRun("saved-reference", metadata["source_video"], directory, metadata["confidence"], result,
                     route=route, gps_samples=samples, gps_source=metadata.get("gps_source", "Dashcam overlay"))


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
    st.video(str(run.result.annotated_path))

    st.download_button(
        "Download annotated video",
        lambda: run.result.annotated_path.read_bytes(),
        "roadside_annotated.mp4",
        "video/mp4",
        on_click="ignore",
    )


def show_review(run: SurveyRun) -> None:
    candidates = {candidate.candidate_id: candidate for candidate in run.result.candidates}
    run_id = run.result.annotated_path.parent.name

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
        if candidate.source_track_ids:
            evidence.caption("Joined tracker IDs " + ", ".join(map(str, candidate.source_track_ids))
                             + f" · {candidate.first_seen_s:.1f}–{candidate.last_seen_s:.1f} s. "
                             "Check the video for a break between assets.")
        if candidate.hits == 1:
            evidence.caption("Seen in one tracked frame. Check the evidence before confirming.")

        with controls, st.form(f"survey-review-{run_id}-{candidate_id}"):
            class_name = st.selectbox(
                "Infrastructure",
                class_names,
                index=class_names.index(saved.class_name or candidate.class_name),
                key=f"survey-class-{run_id}-{candidate_id}",
            )
            decision = st.selectbox(
                "Review decision",
                options=list(decisions),
                index=list(decisions).index(saved_decision),
                format_func=decisions.__getitem__,
                key=f"survey-decision-{run_id}-{candidate_id}",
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


def show_counts(run: SurveyRun, observations: list[AssetObservation]) -> None:
    counts = inventory_status_counts(run.result.candidates, run.reviews)
    plotted = Counter(item.class_name for item in observations if item.route_coordinates is not None)
    st.subheader("Object counts")
    st.dataframe(
        [
            {
                "Object": name,
                "Tracked candidates": sum(counts[name].values()),
                "Confirmed": counts[name]["confirmed"],
                "Needs review": counts[name]["pending"],
                "Excluded": counts[name]["excluded"],
                "On map": plotted[name] if name in MAP_ASSET_CLASSES else None,
            }
            for name in CLASS_NAMES.values()
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("A candidate can be a repeat sighting. Confirmed counts reflect the review.")


def show_dashboard_mask(uploaded, fraction):
    """Decode once per upload and keep only a reduced frame for calibration."""
    cached = st.session_state.get("mask_frame")
    if cached is None or cached[0] != uploaded.file_id:
        with TemporaryDirectory(prefix="mask-preview-") as folder:
            cap = cv2.VideoCapture(str(stage_video(uploaded, Path(folder))))
            try:
                ok, frame = cap.read()
            finally:
                cap.release()
        if not ok:
            st.warning("Could not read the first frame.")
            return
        h, w = frame.shape[:2]
        cached = (uploaded.file_id, cv2.resize(frame, (800, max(1, round(800*h/w)))))
        st.session_state.mask_frame = cached
    preview = cached[1].copy()
    y = round(preview.shape[0]*(1-fraction))
    if y < preview.shape[0]:
        preview[y:] = preview[y:]*.45
        cv2.line(preview, (0, y), (preview.shape[1]-1, y), (0, 190, 255), 2)
    st.image(preview, channels="BGR", caption="Guardrail boxes centred in the shaded area are ignored.")


def detection_settings(uploaded):
    confidence = st.slider("Detection confidence threshold", .10, .90, DEFAULT_CONFIDENCE, .05)
    rail = pole = None
    if st.checkbox("Set separate guardrail and light pole thresholds"):
        rail = st.slider("Guardrail primary confidence", .10, .90, confidence, .05)
        pole = st.slider("Light pole confidence", .10, .90, confidence, .05)
    st.caption("The specialist can recover weaker guardrails after repeated sightings.")
    mask = st.slider("Dashboard exclusion (% from bottom)", 0, 40, 12) / 100
    if uploaded is None:
        st.session_state.pop("mask_frame", None)
    if uploaded is not None and st.checkbox("Preview dashboard exclusion"):
        try:
            show_dashboard_mask(uploaded, mask)
        except (OSError, ValueError, cv2.error) as error:
            st.warning(f"Preview unavailable. {error}")
    reflections = st.checkbox("Check low guardrails for shadows and reflections", False,
                              help="May hide real low rails. Leave off to keep more detections.")
    poles = st.checkbox("Check lamp boxes for a supporting pole", False,
                        help="May hide real poles. Leave off to keep the original pole detections.")
    recover = st.checkbox("Recover weak guardrails across three frames",
                          help="Extends the full-frame search. May include more false alarms.")
    memory = st.slider("Tracking memory (seconds)", .5, 5., 2., .5)
    stitch = st.checkbox("Join matching tracks after short gaps", True,
                         help="Applies to review candidates. Turn off and rerun to review each ID separately.")
    reid = st.checkbox("Use appearance matching (ReID) for the main tracker",
                       help="Experimental. Similar-looking poles can be confused. Rails use a separate tracker.")
    return confidence, SurveySettings(dashboard_fraction=mask, rail_confidence=rail, pole_confidence=pole,
                                      check_reflections=reflections, check_poles=poles,
                                      buffer_seconds=memory, stitch=stitch, reid=reid, recover_rails=recover)


def show_video_detection() -> None:
    run = st.session_state.get("survey_run")
    with st.container(border=True):
        st.subheader("Dashcam video survey")
        uploaded = st.file_uploader("Road video", type=["mp4", "avi", "mov", "mkv"])
        with st.expander("Advanced detection settings"):
            confidence, settings = detection_settings(uploaded)

        if uploaded is not None:
            if run is not None and run.source_id != uploaded.file_id:
                st.session_state.pop("survey_run", None)
                run = None

            if st.button("Run survey", type="primary", width="stretch"):
                try:
                    run = run_survey(uploaded, confidence, settings)
                    st.session_state.survey_run = run
                except Exception as error:
                    st.error(f"Video processing failed. {error}")

        elif run is None and (demo_dir := os.environ.get("DASHCAM_DEMO_DIR")):
            try:
                run = load_saved_survey(Path(demo_dir))
                st.session_state.survey_run = run
            except (OSError, ValueError, KeyError) as error:
                st.warning(f"Could not load the saved survey. {error}")

    if run is not None:
        st.subheader("Survey results")
        st.caption(
            f"{run.source_name} · {run.result.frames_processed:,} frames analysed "
            f"· {run.result.fps:.2f} source fps · {run.result.image_size} px model input "
            f"· threshold {run.confidence:.2f}"
        )
        if run.result.settings is not None:
            applied = run.result.settings
            joins = sum(max(0, len(c.source_track_ids) - 1) for c in run.result.candidates)
            st.caption(f"Guardrail primary {applied.rail_confidence or run.confidence:.2f} · "
                       f"Light pole {applied.pole_confidence or run.confidence:.2f} · "
                       f"Dashboard exclusion {applied.dashboard_fraction:.0%} · "
                       f"{joins} "
                       "track joins. Run the survey again to apply changed settings.")
        show_video_preview(run)
        with st.expander("Review asset candidates"):
            show_review(run)
        route = getattr(run, "route", [])
        samples = getattr(run, "gps_samples", [])
        observations = map_observations(run.result.candidates, run.reviews, route, samples)
        show_counts(run, observations)
        show_journey_map(route, observations, run.reviews, samples,
                         run.result.frames_processed / run.result.fps, getattr(run, "gps_source", ""), run.source_name)


def main() -> None:
    st.set_page_config(page_title="Dashcam Object Detection", layout="wide")
    show_dashboard()
    show_video_detection()


if __name__ == "__main__":
    main()
