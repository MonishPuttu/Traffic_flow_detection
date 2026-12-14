window.CFG = {
 "name": "Traffic Flow Monitoring", "accent": "#7EE2B8", "accent2": "#2A7B61",
 "arch": {"cols": [
   [{"t":"Video source","s":"camera stream / file"}],
   [{"t":"YOLOv8s detector","s":"class-aware thresholds"},{"t":"Box filters","s":"min/max area · size"}],
   [{"t":"DeepSORT tracker","s":"stable IDs · tlwh input"}],
   [{"t":"Line-crossing counter","s":"per-lane counts"}],
   [{"t":"FastAPI","s":"/video_feed · /metrics"},{"t":"Prometheus","s":"Grafana · alerts"}]],
  "edges": [["Video source","YOLOv8s detector"],["YOLOv8s detector","Box filters"],["Box filters","DeepSORT tracker"],["DeepSORT tracker","Line-crossing counter"],["Line-crossing counter","FastAPI"],["FastAPI","Prometheus"]]},
 "decisions": [
  {"t":"Stability over raw accuracy","b":"Fixed the tracker's input format and require stable hits before counting, so one car is one count."},
  {"t":"Filter noise before tracking","b":"Class-aware confidence and box-area filters keep trucks and buses while dropping false positives."},
  {"t":"Tunable per camera","b":"Every threshold is an environment variable, with high-recall and high-precision presets. No code changes."}],
 "stack": ["Python","YOLOv8","DeepSORT","OpenCV","FastAPI","Prometheus","Grafana","Docker"],
 "metrics": [{"v":31.3,"dec":1,"l":"FPS · live dashboard run"},{"v":12.06,"dec":2,"suf":" ms","l":"inference per frame"},{"raw":"0","l":"ID switches"}],
 "note": "FPS and latency from the project's own dashboard run (GPU); street-clip counts from a CPU run.",
 "skills": ["Computer vision","Real-time video pipelines","Observability","Python backend"],
 "person": {"name":"Monish Puttu","role":"Software engineer · full-stack, AI & ML systems","links":["github.com/monishputtu","monishputtu.com"],"status":"Open to opportunities"}
};
