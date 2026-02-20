"""
config.py — Centralised configuration for Smart Retail Analytics System.

Edit ZONES to match your store's floor plan.
Vertices are (x, y) pixel coordinates in the source video resolution.
Use a tool like https://www.image-map.net/ to pick coordinates on a frame screenshot.
"""

import numpy as np

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
MODEL_PATH = "yolov8n.pt"          # auto-downloads on first run (~6 MB)
CONFIDENCE_THRESHOLD = 0.40        # min detection confidence
IOU_THRESHOLD = 0.50               # NMS IOU threshold

# ─────────────────────────────────────────────
# Zone Definitions  ← EDIT THESE
# Each zone is a dict with:
#   name     : display label
#   vertices : Nx2 numpy array of (x, y) polygon corners
#   color    : BGR tuple for the overlay fill
# ─────────────────────────────────────────────
# Default zones assume a 1280×720 video.
# Adjust vertices to your actual video resolution & store layout.

ZONES = [
    {
        "name": "Entrance",
        "vertices": np.array([
            [0,   0],
            [320, 0],
            [320, 200],
            [0,   200],
        ], dtype=np.int32),
        "color": (0, 255, 128),   # green-ish
    },
    {
        "name": "Aisle 1",
        "vertices": np.array([
            [320, 0],
            [640, 0],
            [640, 360],
            [320, 360],
        ], dtype=np.int32),
        "color": (255, 200, 0),   # amber
    },
    {
        "name": "Aisle 2",
        "vertices": np.array([
            [640, 0],
            [960, 0],
            [960, 360],
            [640, 360],
        ], dtype=np.int32),
        "color": (0, 180, 255),   # sky-blue
    },
    {
        "name": "Checkout",
        "vertices": np.array([
            [960,  520],
            [1280, 520],
            [1280, 720],
            [960,  720],
        ], dtype=np.int32),
        "color": (180, 0, 255),   # purple
    },
]

# ─────────────────────────────────────────────
# Heatmap
# ─────────────────────────────────────────────
HEATMAP_ALPHA   = 0.6     # blending strength over raw frame (0=invisible,1=opaque)
HEATMAP_RADIUS  = 40      # gaussian blur radius for each centroid point
HEATMAP_DECAY   = 0.999   # per-frame decay (1.0 = no decay, 0.99 = slow fade)

# ─────────────────────────────────────────────
# Tracker
# ─────────────────────────────────────────────
TRACK_THRESH          = 0.45
TRACK_BUFFER          = 30   # frames to keep a "lost" track before dropping
MATCH_THRESH          = 0.8
FRAME_RATE            = 30   # used by ByteTrack internally
