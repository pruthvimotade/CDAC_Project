# CDAC V8 — Dashcam Object Detection

**BoT-SORT improvements** · Git tag `cdac-v8-botsort`

V8 keeps lost tracks for two seconds by default and joins likely matches across brief gaps. Reviewers can trace joined candidates back to their original track IDs. Appearance matching (ReID) and weak guardrail recovery are optional. The bundled YOLOv8 model weights are unchanged.

The CDAC pilot finds four roadside assets in car-mounted dashcam footage: **light poles, zebra crossings, guardrails, and speed breakers**. It uses the supplied YOLOv8 checkpoint, BoT-SORT for tracking, OpenCV for video processing, and Streamlit for review.

The video workflow makes clip-level asset candidates. Reviewers verify each candidate against a timestamped evidence image. A candidate may be confirmed, corrected to another class, or excluded as a duplicate or false positive.

## Run on a Mac

From this project directory, use native Python 3.12 and install the requirements in a fresh virtual environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

On Windows, use `py -3.12 -m venv .venv` and use `.venv\Scripts\python.exe` for the last two commands. The app uses `models/roadside-combined-v5.pt` and installs its FFmpeg runtime with the Python dependencies.

## Process a video

1. Upload an original dashcam clip and choose **Run survey**. The dashboard extracts camera GPS from the video and runs the V6 detector using its default threshold.
2. Open a candidate, inspect its evidence frame, and confirm it, correct its class, or exclude it. Confirm a physical object once per clip. For guardrails, use one record per visibly continuous segment. Review short tracks and interrupted tracks carefully.
3. Download the annotated MP4 and the confirmed inventory with evidence. The evidence ZIP holds the CSV and JPEGs together. Download the candidate audit CSV to retain pending and excluded rows. Streamlit keeps reviews for the current session, so save the exports before closing it.
4. **Object counts** shows tracked candidates, confirmed tracks, pending reviews, exclusions and mapped tracks for each class. The journey map updates when you save a review.

The detector analyses every decoded source frame in order. The dashboard reports analysed frames and source FPS. Clearer original footage retains more detail on distant assets.

The dashboard processes video at a fixed 960 px input size and shows the annotated video automatically after processing. Guardrail detections from the specialist and V5 are merged before guardrail tracking. V5 supplies zebra crossings, light poles, and speed breakers.

The CSV includes first, last, and best observations in seconds relative to the start of the uploaded clip. Its confidence field is the detector score for the best observation. Frame counts describe detections in the tracking output. Physical asset counts come from the review. The annotated preview uses a fixed output frame rate, so its playback times may differ from source timestamps on variable-frame-rate footage.

### Adjust a dashcam survey without retraining

Open **Advanced detection settings** before running a new survey. Saved surveys retain their original results.

- **Dashboard exclusion** ignores guardrails centred in the bottom 12% by default. Preview the boundary on the first uploaded frame and adjust it to the camera. Zero disables the exclusion. This only filters guardrail boxes. It leaves video pixels, GPS, crossings and speed breakers intact.
- **Shadow and reflection checks** reject broad low strips and look for vertical supports on low horizontal boxes. **Pole checks** screen compact overhead fixtures, wide boxes and warm glare with no continuing shaft. These heuristics can miss partially hidden poles, unlit supports and low rails. Both checks are off by default to preserve genuine detections. Enable them individually to compare.
- **Separate thresholds** override the main confidence for poles and primary rails. The specialist also tests normal and mirrored right-side crops. Extra views need another frame of support, or two prior frames for weak proposals. A primary threshold of 0.30 permits repeated proposals down to 0.14. Extra passes cost CPU time. Optional **Recover weak guardrails across three frames** adds a tighter 960 px right-side crop, searches the full frame at the lower score and lets repeatedly supported weak rails start tracks. Review these for false alarms.
- **Tracking memory** defaults to two seconds at the source FPS. Optional appearance matching uses the bundled main detector's features. It is off by default because nearby poles can look alike. The rail tracker uses geometry.
- **Join matching tracks** combines unambiguous, non-overlapping sightings within one clip. Rails require the same side, overlap in image position and a gap of at most 1.25 seconds. Other assets use short-term motion and size over gaps up to 0.85 seconds. Both limits are capped by tracking memory. The review uses the first ID, summed observations and the best evidence image. When joins occur the CSV includes pipe-separated source_track_ids. Video IDs are original tracking IDs. Disable joining and rerun to inspect fragments separately.

Confirm physical assets manually. Short gaps at real junctions can resemble occlusions, and longer interruptions may still create multiple candidates.

You can also run the same video pipeline without Streamlit:

```sh
.venv/bin/python track_video.py input_videos/daylight.mp4 --output-dir output_videos/daylight-run
```

The output folder holds the annotated video, evidence JPEGs, and a baseline candidate CSV. Use a new or empty folder for each run.
Add `--imgsz 960` to run the far-side pole mode.

Pass a folder to process a collection sequentially:

```sh
.venv/bin/python track_video.py /path/to/dashcam-clips --output-dir output_videos/daylight-batch
```

The folder mode makes separate results for each clip and writes `batch_summary.csv` with candidate totals by class. Review each clip before treating those totals as counts of physical assets. A failed clip is listed in the summary and the runner continues with the next video.

## Extract GPS from a dashcam overlay

Run the GPS extractor from the project folder. It uses OpenCV and local OCR, independently of YOLO, model weights and Streamlit. It reads the on-screen F7N Elite speed and coordinate line. The default lower-left crop is calibrated for that layout and scales with the image resolution. GPS-only use requires OpenCV and NumPy, which are already in the project requirements.

```bash
.venv/bin/python extract_gps.py /path/to/CDAC_1.mp4 --output-dir output_videos/gps-CDAC_1
```

By default, the extractor reads the first source frame at or after 0 s, 1 s, 2 s and so on, with at most one reading per frame. Use `--interval-s` to change the spacing. For an equivalent overlay in a different rectangle, set `--crop LEFT TOP RIGHT BOTTOM` in normalized frame coordinates from 0 to 1, measured from the top left. The reference crop at 2560 × 1440 covers pixel columns 42–1019 and rows 1338–1387. The local glyph OCR profile expects the same font and field spacing, including two-digit degrees, four decimal places and the N/E markers used on this clip.

- `gps_samples.csv` keeps every attempted sample, zero-based source frame index, elapsed video seconds, both coordinates, displayed speed, raw OCR text, status and diagnostics. A missing speed leaves the speed cell empty and preserves any valid coordinates. Unreadable samples are kept for review.
- `gps_route.csv` keeps the first sampled timestamp in each consecutive run of the same coordinate pair. A gap in readable samples does not create a second copy of the preceding position. Each route point after the first includes distance, elapsed interval and implied travel speed from the previous point. `--max-jump-m` and `--max-travel-speed-kmh` control the jump flags (defaults 250 m and 180 km/h). Flagged points remain in the CSV and contribute to the reported route length so they can be checked.
- `gps_summary.json` records attempted, parsed and rejected counts, route endpoints, update intervals, maximum segment length and total length. The total is the sum of great-circle segments between the retained coordinates.

On the reference `CDAC_1.mp4` clip, 121 one-second samples all parsed, including all displayed speeds. The retained route has 25 positions, spans 1.997 km, and has no flagged jumps. The observed median gap is 5.0 s at the one-second sampling resolution. The frame-by-frame reference is 5.1 s.

These are **camera positions at observation time**. The overlay publishes coordinates intermittently and rounds to four decimal places. Use the source video and elapsed timestamp to join observations in later phases.

## Journey map

Upload the original dashcam video and choose **Run survey**. The dashboard processes all four V6 asset classes and automatically reads GPS from the same video. The results show annotated playback, the original candidate review, class counts, and a map of the travelled route with start and finish markers.

The street map shows actual road, building, water and locality geometry from a local OpenStreetMap extract. **Matched road** shows the route returned by local OSRM. **Raw GPS** shows the original trace for comparison. The player moves along matched road segments using the dashcam timestamps and uses dashed GPS interpolation where matching fails. Flagged jumps and gaps over 45 seconds are excluded. **Sync video** appears when the browser lets the map connect to the annotated video player.

Light poles, speed breakers and zebra crossings have separate symbols and category filters. Search by asset ID or category and select a marker to see its estimated location, timestamp, score and evidence frame. **Confirmed assets** reflects the existing review, where you can confirm, correct or exclude entries. Guardrail tracks remain available in the annotated video, counts and review.

The app uses the closest suitable tracked frame and interpolates between nearby GPS fixes. It estimates pole side from track boxes over several frames in a forward-facing video. With insufficient evidence it uses the observation time or leaves the side unknown. Roadside icon offsets depict side and have no measured lateral distance. Nearby tracks of the same type and side can share a numbered symbol.

The dashboard checks timed embedded GPS if ExifTool is available, then tries the F7N overlay and decimal coordinates in the top or bottom of the frame. The alternate-layout reader uses Apple Vision through the macOS Command Line Tools, or Tesseract if available. Coordinates require hemisphere or latitude/longitude labels, or an explicit `GPS:` pair. Metadata support depends on the camera's recording format. The annotated video and review are available even when a clip has no usable GPS.

The dashboard uses the street map for playback. Roadside offsets are visual guides. Start and finish markers show GPS coordinates and nearby locality names from the bundled [India place-name index](assets/india-place-names.md). The GeoJSON download includes raw samples, original and matched positions, match confidence, timestamped lines and approximate asset coordinates.

**GPS positions** counts recorded route points after collapsing consecutive repeated coordinates. **Tracks on map** counts plotted asset tracks out of eligible tracks. Tracking may assign multiple IDs to a physical asset, and nearby tracks can share one numbered marker.

Set `DASHCAM_DEMO_DIR` to a saved local survey directory to preload a demonstration. It contains `survey.json`, `roadside_annotated.mp4`, `asset_candidates.csv`, `evidence/` and the standalone extractor's `gps/` outputs. Regular uploads need only the video.

### Prepare a local road network

On macOS, install `osrm-backend` and `osmium-tool` with Homebrew. Download a [Geofabrik OpenStreetMap extract](https://download.geofabrik.de/) for the region you want to survey. Build the basemap and OSRM graph from the same `.osm.pbf` file. The expanded local demo uses survey.osm.pbf from Western India. For that extract use survey instead of region below and pass --output output_videos/map-data/survey.sqlite3 to src.osm_basemap.

```sh
mkdir -p output_videos/map-data
.venv/bin/python -m src.osm_basemap output_videos/map-data/region.osm.pbf
osrm-extract -p "$(brew --prefix osrm-backend)/share/osrm/profiles/car.lua" output_videos/map-data/region.osm.pbf
osrm-partition output_videos/map-data/region.osrm
osrm-customize output_videos/map-data/region.osrm
osrm-routed --algorithm mld --ip 127.0.0.1 --port 5005 output_videos/map-data/region.osrm
```

Keep OSRM running while using Streamlit. The app checks `output_videos/map-data/survey.sqlite3` (falling back to `basemap.sqlite3`) and `http://127.0.0.1:5005` by default. Set `DASHCAM_OSM_DB` for another local basemap and `DASHCAM_OSRM_URL` for another loopback routing service. The app keeps raw GPS and the asset inventory available outside the prepared area or when OSRM is unavailable. For satellite mode, set `DASHCAM_SATELLITE_TILES` to the loopback XYZ URL of imagery you are authorized to serve, such as `http://127.0.0.1:8080/{z}/{x}/{y}.png`.

Street geometry is © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The generated basemap retains selected road, building, water, park, and landmark geometries from the supplied extract. The map renders those public vectors locally with Leaflet.

## Prepare one training dataset

From the project root, merge the four supplied Roboflow exports into one YOLO detection dataset. Choose a new destination for the merge.

```sh
.venv/bin/python -m training.prepare_dataset "$HOME/Downloads/CDAC_V2" runs/combined-data
.venv/bin/python -m training.train --data runs/combined-data/data.yaml --device cpu
```

The preparation step converts polygon annotations to enclosing boxes, remaps the four classes to the application's class IDs, and removes detected duplicate images and overlapping source files. The dataset report records these exclusions. Some nearby frames from the same drive can still appear in separate supplied splits, so use a complete independent drive to measure field performance.

Use one label per physical light pole, covering its visible shaft, arms, and fixtures. Some supplied labels cover only the fixture or split a double-arm pole into pieces. Correct these cases and add fully labeled near-side, median, and opposite-side examples before judging a new production checkpoint. Check images from the single-class exports for other visible target assets that need labels. Keep comparison results for all four classes so gains on light poles can be checked alongside zebra crossing, speed breaker, and guardrail performance.

The training command starts from the deployed checkpoint and saves a candidate in `runs/training/`. Use `--weights models/best.pt` to start from the original V2 checkpoint. Compare candidates on held-out video before deploying them.

The balanced V4 deployment starts from the previous pole-focused model. A two-epoch CPU fine-tune used 108 speed-breaker images converted from the local TensorFlow records, 40 reviewed light-pole images, and 26 road-level crossing images. The run also used existing guardrail and other replay images, including hand-labeled dashcam poles. V4 applies 45% of the fine-tuning weight change to V3. On the 221-image comparison set, overall mAP50 moved from 45.1% to 49.9%. On the previous 300-image benchmark, it moved from 70.4% to 70.8%. The two checks use the same inputs for each checkpoint. The speed-breaker archives contain similarly named frames in both publisher splits, so verify generalization with complete new car-mounted dashcam clips.

The combined checkpoint uses three fine-tuning epochs at 640 px on 6,839 training images. The dataset combines the four original Roboflow exports, the two supplementary Roboflow exports, the Kaggle speed-breaker data, and reviewed dashcam frames. Validation and test retain eligible publisher splits after screening for overlap. On 1,383 test images at 960 px, the combined checkpoint measured 59.14% mAP50, 62.74% macro precision, and 63.65% macro recall. It matched 17 of 19 reviewed pole boxes across six dashcam frames at 0.30 confidence and IoU 0.50.

### Guardrail specialist

The specialist uses 1,347 training images, including 838 from the supplemental guardrail export, along with 396 validation and 209 test images after duplicate and split-overlap screening. The supplemental [guardrail export](https://universe.roboflow.com/asano/guardrail_ditection3/dataset/3) provides bridge-rail, metal-guardrail, rusted-guardrail, pipe-rail and vertical-fence labels. The first three types map to the app’s Guardrail class. The export has no concrete-barrier or temporary sheet-panel label. The bundled V6 specialist was fine-tuned from V5 for four epochs at 640 px, using batch size eight and AdamW.

On 209 held-out images at 960 px, the specialist alone reached 77.70% guardrail AP50. V5 reached 57.41% on the same split. At 0.30 confidence, precision and recall were 80.69% and 73.13% for the specialist and 70.73% and 54.38% for V5. The video pipeline can use either model’s guardrail boxes before assigning guardrail track IDs.

## Measure accuracy across dashcam conditions

- First make a manual inventory on a short, **original** daylight clip. Record the class and an example timestamp for every physical asset. Compare the candidate and reviewed counts by class. Inspect both missed assets and duplicate IDs because those errors can cancel out in a total count.
- Keep complete drives or road sections together when splitting training, validation, and testing. Use a separate route for the final check. Avoid counting adjacent frames of the same asset as independent test examples.
- Collect hard examples from multiple areas. Include different pole designs, painted and galvanised barriers, faded or coloured markings, speed breaker profiles, glare, shadows, wet roads, and different camera heights. Include similar-looking markings and road features as negatives. Keep class definitions consistent across locations.
- Report precision, recall, misses, duplicate counts, and false positives by class and route. Tune confidence on validation footage and use the held-out drives to check the chosen settings. The current checkpoint is the baseline for this comparison.

In the supplied set, keep the consecutive `001819F` and `001821F` clips together. Use `001908F` for hill-curve guardrails, `002499F` for daylight highway guardrails and median light poles, and `002934F` for an urban crossing partly hidden by pedestrians. Keep `002946F` as a separate twilight stress test. Collect clear speed-breaker examples for a balanced benchmark.

### Manual count comparison

Save the four independently checked counts in a CSV:

```csv
class_name,count
Zebra Crossing,0
Guardrail,0
Light Pole,0
Speed Breaker,0
```

Replace the example counts with the manual counts from your video, then compare them with the candidate export:

```sh
.venv/bin/python -m src.evaluation output_videos/daylight-run/asset_candidates.csv manual_counts.csv
```

To compare the original predictions from Streamlit, use its candidate audit CSV. Use `--confirmed-only` with the reviewed inventory CSV to compare confirmed counts. Check evidence and timestamps for the cause of each discrepancy.

### Field data for the next survey checks

Chainage and guardrail length require a synchronized position log and verified pass-by times at both ends of a segment. The supplied recordings show coordinates in the image. Treat any locations transcribed from that display as approximate. Lamp status requires a night drive paired with the daytime pole inventory. Use the unpaired twilight recording to check visibility and glare.

## Project structure

| Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit upload, detection results, review, and export |
| `track_video.py` | Command-line video runner |
| `config/` | Model path, display class names, and default confidence |
| `src/` | Detection, video processing, inventory, and count comparison |
| `assets/` | Dashboard styling and highway photograph |
| `training/` | Combined dataset preparation and YOLOv8 fine-tuning |
| `models/guardrail-specialist.pt` | Supplemental detector for guardrails in the video workflow |
| `models/roadside-combined-v5.pt` | Active checkpoint fine-tuned on the combined seven exports and reviewed dashcam frames |
| `models/roadside-balanced-v4.pt` | Previous checkpoint used to initialize the combined training run |
| `models/roadside-poles-v3.pt` | Previous four-class checkpoint with focused pole training |
| `models/best.pt` | Original four-class V2 checkpoint |
| `tests/` | Checks for the processing and inventory behavior |

Run the automated checks with `.venv/bin/python -m unittest discover -s tests -v`.
