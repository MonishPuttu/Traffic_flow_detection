# /brag plan — Traffic_flow_detection

**What it is:** Multi-lane vehicle detection and counting — YOLOv8 detects, DeepSORT tracks, and a track crossing a lane line is counted — served by FastAPI with a live `/video_feed` viewer and Prometheus metrics.
**Who it's for:** Traffic/smart-city engineers and anyone evaluating CV + MLOps skills.
**What sets it apart:** It's not just a notebook — tuned detection filters, stable tracking, a live dashboard and scrape-able telemetry, all Dockerized.
**Most impressive claim:** 31.3 FPS with 12 ms inference and 0 ID switches in the live dashboard.
**Visual hook:** Real annotated footage with boxes, IDs and lane lines — "Every vehicle. Detected, tracked, counted."
**Tone:** polished — the dashboard's own light palette and Manrope.
**Share caption:** "Traffic flow, measured."

## What's real
- **Footage + counts:** `traffic_analysis.run_traffic_analysis` from this repo, unmodified, was run (CPU) on a public 38-second street clip (`input_video.mp4` from github.com/ahmetozlu/vehicle_counting_tensorflow, upscaled to 1280×704) with `yolov8s.pt`, two count lines placed for that street via `COUNT_LINES`, and `frame_callback` recording the annotated frames. Result: car 8, truck 1, 4,053 detections, 1 ID switch, 906 frames. The on-screen counters are that run's per-frame `metrics_dict`. (The repo's own `test_video2.mp4` is not committed, so it couldn't be used.)
- **Dashboard:** the viewer screenshot (31.3 FPS, 12.06 ms inference, 15.82 ms tracking, 0 ID switches) is the project's own capture used on the Portfolio site (`thumbnails/trafficflow.webp`).
- **Prometheus lines:** metric names from `api_server.py`, values from the run above.
- Colors/font from the `/viewer` HTML in `api_server.py`: `--bg #f5f7fb`, `--good #2a7b61`, Manrope.

## Storyboard (21s, 1920×1080 @ 30fps)
| # | Time | Scene | On screen |
|---|------|-------|-----------|
| 1 | 0.0–3.4 | **Hook** | Real annotated footage, live count chip — "Every vehicle. Detected, tracked, counted." |
| 2 | 3.4–6.6 | **Reveal** | "Traffic Flow Monitoring" + "Live roadway analysis with low-latency performance telemetry" + stack pills |
| 3 | 6.6–11.2 | **How it counts** | Footage in the viewer card with live car/truck/track counters; 1 YOLOv8 detects · 2 DeepSORT tracks · 3 Lines count |
| 4 | 11.2–15.4 | **Telemetry** | Real dashboard screenshot + "31.3 FPS" callout |
| 5 | 15.4–18.4 | **Observability** | `curl localhost:8000/prometheus` output |
| 6 | 18.4–21.0 | **Outro** | "Traffic flow, measured." + GitHub link |

## Recruiter cut (36 s, no narration)
The current `brag.mp4` is aimed at recruiters and hiring managers: the product story above, then an engineering segment and a "Built by" end card. No voice-over.

| Time | Segment |
|------|---------|
| 0–18.4 s | Product cut (scenes above) |
| 18.4–30.0 s | **Under the hood**: architecture (Video source → YOLOv8s detector / Box filters → DeepSORT tracker → Line-crossing counter → FastAPI / Prometheus) → **Why it's built this way** (3 decisions) → **Stack & results** |
| 30.0–32.4 s | Product outro |
| 32.4–end | **Built by Monish Puttu**: Software engineer · full-stack, AI & ML systems · this project shows Computer vision, Real-time video pipelines, Observability, Python backend · github.com/monishputtu · monishputtu.com |

Engineering decisions shown:
1. **Stability over raw accuracy** — Fixed the tracker's input format and require stable hits before counting, so one car is one count.
2. **Filter noise before tracking** — Class-aware confidence and box-area filters keep trucks and buses while dropping false positives.
3. **Tunable per camera** — Every threshold is an environment variable, with high-recall and high-precision presets. No code changes.

Stack: Python, YOLOv8, DeepSORT, OpenCV, FastAPI, Prometheus, Grafana, Docker
Metrics: 31.3 (FPS · live dashboard run); 12.06 ms (inference per frame); 0 (ID switches) — FPS and latency from the project's own dashboard run (GPU); street-clip counts from a CPU run.

Sources for re-rendering are in `brag-output/src/` (composition, `tech.config.js`, `audio.json`); rebuild with the `project-showcase` skill's `recruiter_cut.py`.
