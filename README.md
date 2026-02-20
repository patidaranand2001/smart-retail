# 🛒 Smart Retail Analytics System

A real-time retail intelligence platform that processes store video to track customers, generate heatmaps, and count zone occupancy — all through a sleek web dashboard.

> **Stack:** YOLOv8 · ByteTrack · Supervision · Streamlit · Plotly · OpenCV

---

## 🎯 Live Inference Demo

![Inference — People: 8 tracked across zones with heatmap overlay and movement trails](img/image.png)

> *Real output from the pipeline: **8 people** tracked with persistent IDs, **heatmap blobs** showing dwell areas, **movement trails**, and **zone overlays** (green = Entrance, cyan = Aisle 1, orange = Aisle 2).*

---

## ✨ Features

| Feature | Description |
|---|---|
| 👤 **Person Detection** | YOLOv8 (`yolov8n.pt`) detects people in every frame |
| 🔁 **Persistent Tracking** | ByteTrack assigns stable IDs across frames (no double-counting) |
| 🌡️ **Heatmap** | Cumulative colour overlay shows where customers spent the most time |
| 📐 **Zone Occupancy** | Polygonal ROI zones (Entrance, Aisle 1, Aisle 2, Checkout) counted in real time |
| 🗺️ **Movement Trails** | Trajectory traces drawn behind each tracked person |
| 📊 **Analytics Charts** | Live occupancy-over-time line chart per zone |
| 🖥️ **Streamlit Dashboard** | Upload video → watch annotated stream → view results |

---

## 📁 Project Structure

```
vid-insight/
├── app.py              # Streamlit dashboard (UI + processing loop)
├── processor.py        # CV pipeline: detection → tracking → heatmap → zones
├── config.py           # Zone definitions & global constants  ← EDIT THIS
└── requirements.txt    # Python dependencies
```

---

## 🚀 Quick Start

### 1. Create & activate virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

> On first run, YOLOv8 auto-downloads `yolov8n.pt` (~6 MB).

### 3. Launch the dashboard

```powershell
streamlit run app.py
```

Browser opens at **`http://localhost:8501`**

---

## 🖥️ Dashboard Usage

1. **Sidebar → Upload Video** — pick any `.mp4 / .avi / .mov / .mkv` file with people
2. **Frame skip slider** — set to `2–5` for faster processing (minor accuracy trade-off)
3. Click **▶ Process Video**
4. Watch the **📹 Live Feed** tab — bounding boxes, track IDs, zone overlays, live count
5. When done, open **🌡️ Heatmap** — colour-mapped density view
6. Open **📊 Analytics** — per-zone occupancy line chart over time

---

## ⚙️ Customising Zones

Edit `config.py` to define zones that match **your actual store layout**.

```python
ZONES = [
    {
        "name": "Checkout",
        "vertices": np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ], dtype=np.int32),
        "color": (180, 0, 255),   # BGR
    },
    # Add more zones...
]
```

**Tip:** Take a screenshot of a video frame, use [image-map.net](https://www.image-map.net/) to pick pixel coordinates, then paste them as `vertices`.  
Default zones assume **1280×720** resolution — adjust for your video.

---

## 🧠 Pipeline Architecture

```
Video Frame
    │
    ▼
YOLOv8 Inference ──► Filter: class=person, conf≥0.40
    │
    ▼
ByteTrack ──► Stable tracker IDs across frames
    │
    ├──► Heatmap Accumulator  (Gaussian blur + decay over time)
    │
    ├──► PolygonZone Trigger  (per-zone people count)
    │
    └──► Annotated Frame      (boxes + IDs + trails + zones + heatmap blend)
```

---

## 🔧 Key Configuration (`config.py`)

| Constant | Default | Description |
|---|---|---|
| `MODEL_PATH` | `yolov8n.pt` | YOLOv8 model (n/s/m/l/x) |
| `CONFIDENCE_THRESHOLD` | `0.40` | Detection min confidence |
| `HEATMAP_ALPHA` | `0.6` | Heatmap overlay intensity |
| `HEATMAP_RADIUS` | `40` | Blur radius per centroid |
| `HEATMAP_DECAY` | `0.999` | Old-heat fade rate per frame |
| `TRACK_BUFFER` | `30` | Frames before losing a track |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `ultralytics` | YOLOv8 detection engine |
| `supervision` | ByteTrack, PolygonZone, annotators |
| `opencv-python-headless` | Frame processing |
| `streamlit` | Web dashboard |
| `plotly` | Interactive charts & heatmap viz |
| `numpy` | Array math |
| `Pillow` | Image I/O |

---

## 📝 License

MIT — free to use, modify, and distribute.
