# TrafficVision

TrafficVision analyzes fixed-camera road footage. It detects and tracks vehicles, counts crossings by direction, and turns track histories into traffic summaries. With a measured scene calibration, it can also estimate vehicle speeds.

![TrafficVision demo showing vehicle detections and tracked movement](docs/demo.gif)

## What the pipeline produces

| Output | How it is generated |
| --- | --- |
| Vehicle tracks and directional counts | YOLO11 detections, ByteTrack IDs, and a configurable counting line. |
| Speed estimates | A camera-specific perspective transform maps image points to ground-plane distances. |
| Congestion and incident flags | Rules use traffic density and track behavior. Flags are for review, not confirmed incidents. |
| Reports | Annotated footage and downloadable analytics through the Streamlit interface or FastAPI service. |

## Run locally

Run these commands from the repository root with a virtual environment active. On first use, the detector may need to download model weights.

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

For a scriptable run or the API, use either entry point:

```bash
python -m src.pipeline --source path/to/video.mp4 --output outputs/annotated.mp4
python -m uvicorn api.main:app --port 8000
```

Open [the local API docs](http://localhost:8000/docs) after starting the service. For a quick health check, use `GET /health`.

## Calibration and limits

| Calibration status | How to interpret it |
| --- | --- |
| `illustrative` | Example geometry for demos; not a field measurement. |
| `uncalibrated` | No usable measurement calibration was supplied. |
| `user_attested` | The operator supplied and attested to measured geometry; it has not been independently verified. |
| `verified` | Reserved for independent verification; the JSON upload path cannot assign it. |

See [the calibration tool](tools/calibrate.py) and the [sample data notes](data/README.md). Recalibrate if the camera moves. A flat roadway within the calibration region is assumed, long occlusions can break tracks, and processing speed depends on the hardware and video. This project is not a traffic enforcement system.

## Code and tests

- [Pipeline](src/pipeline.py) connects detection, tracking, analytics, and reporting.
- [Calibration code](src/perspective.py) validates the transform and records its provenance.
- [Tests](tests/) cover pipeline components, API behavior, and report generation. Run `python -m pytest -v` from the repository root with test dependencies installed.
- [Data notes](data/README.md) cover sample data and the UA-DETRAC benchmark.

Original code: [MIT License](LICENSE). Check [Ultralytics’ separate licensing terms](https://www.ultralytics.com/license) for YOLO and its model weights.
