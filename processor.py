"""
processor.py — Core Computer Vision pipeline for Smart Retail Analytics.

Pipeline per frame:
  1. YOLOv8 inference  →  bounding boxes for 'person' class
  2. ByteTrack update  →  stable tracker IDs
  3. Heatmap update    →  accumulate centroid positions
  4. Zone counting     →  count IDs inside each PolygonZone
  5. Annotation        →  draw everything onto the frame
"""

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

from config import (
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    ZONES,
    HEATMAP_ALPHA,
    HEATMAP_RADIUS,
    HEATMAP_DECAY,
    TRACK_THRESH,
    TRACK_BUFFER,
    MATCH_THRESH,
    FRAME_RATE,
)


class RetailProcessor:
    """
    Encapsulates the full retail analytics CV pipeline.

    Usage:
        proc = RetailProcessor()
        annotated_frame, metrics = proc.process_frame(bgr_frame)
    """

    def __init__(self):
        # ── Detection model ──────────────────────────────────────────────
        self.model = YOLO(MODEL_PATH)
        self.person_class_id = 0   # COCO class 0 = 'person'

        # ── Tracker ──────────────────────────────────────────────────────
        self.tracker = sv.ByteTrack(
            track_activation_threshold=TRACK_THRESH,
            lost_track_buffer=TRACK_BUFFER,
            minimum_matching_threshold=MATCH_THRESH,
            frame_rate=FRAME_RATE,
        )

        # ── Annotators ───────────────────────────────────────────────────
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.55,
            text_thickness=1,
            text_padding=4,
        )
        self.trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=50)

        # ── Zones ────────────────────────────────────────────────────────
        # Built lazily once the first frame size is known
        self._zones_ready = False
        self.polygon_zones: list[sv.PolygonZone] = []
        self.zone_annotators: list[sv.PolygonZoneAnnotator] = []

        # ── Heatmap accumulator ──────────────────────────────────────────
        self._heatmap: np.ndarray | None = None   # float32, shape (H, W)

        # ── History for charts ───────────────────────────────────────────
        self.frame_count: int = 0
        self.total_count_history: list[int] = []
        self.zone_count_history: dict[str, list[int]] = {
            z["name"]: [] for z in ZONES
        }

    # ─────────────────────────────────────────────────────────────────────
    def _init_zones(self, frame_wh: tuple[int, int]):
        """Initialise PolygonZone objects once the video dimensions are known."""
        w, h = frame_wh
        self.polygon_zones = []
        self.zone_annotators = []

        for cfg in ZONES:
            zone = sv.PolygonZone(
                polygon=cfg["vertices"],
            )
            self.polygon_zones.append(zone)

            # Build a colour with alpha from the BGR tuple
            r, g, b = cfg["color"][2], cfg["color"][1], cfg["color"][0]
            color = sv.Color(r=r, g=g, b=b)
            annotator = sv.PolygonZoneAnnotator(
                zone=zone,
                color=color,
                thickness=3,
            )
            self.zone_annotators.append(annotator)

        self._zones_ready = True

    # ─────────────────────────────────────────────────────────────────────
    def _update_heatmap(self, centroids: np.ndarray, shape: tuple[int, int]):
        """Add centroid blobs to the floating-point heatmap accumulator."""
        h, w = shape
        if self._heatmap is None:
            self._heatmap = np.zeros((h, w), dtype=np.float32)

        # Decay old heat
        self._heatmap *= HEATMAP_DECAY

        blob = np.zeros((h, w), dtype=np.float32)
        for cx, cy in centroids:
            cx, cy = int(cx), int(cy)
            if 0 <= cx < w and 0 <= cy < h:
                blob[cy, cx] += 1.0

        # Gaussian blur to spread the heat
        ksize = max(3, HEATMAP_RADIUS * 2 + 1)
        if ksize % 2 == 0:
            ksize += 1
        blob = cv2.GaussianBlur(blob, (ksize, ksize), HEATMAP_RADIUS / 3)
        self._heatmap += blob

    # ─────────────────────────────────────────────────────────────────────
    def get_heatmap_overlay(self, background: np.ndarray) -> np.ndarray:
        """
        Return a BGR image: background blended with the colourised heatmap.
        If no heatmap data yet, returns the background unchanged.
        """
        if self._heatmap is None or self._heatmap.max() == 0:
            return background.copy()

        normed = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX)
        colored = cv2.applyColorMap(normed.astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(background, 1 - HEATMAP_ALPHA, colored, HEATMAP_ALPHA, 0)

    # ─────────────────────────────────────────────────────────────────────
    def get_heatmap_array(self) -> np.ndarray | None:
        """Return the normalised 0-255 heatmap (for Plotly display)."""
        if self._heatmap is None or self._heatmap.max() == 0:
            return None
        normed = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX)
        return normed.astype(np.uint8)

    # ─────────────────────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Run the full pipeline on one BGR frame.

        Returns:
            annotated  : BGR ndarray with boxes, IDs, zones, heatmap blend
            metrics    : dict with keys:
                           total_count  : int
                           zone_counts  : {zone_name: count}
                           frame_index  : int
        """
        h, w = frame.shape[:2]

        # Lazy zone + heatmap init
        if not self._zones_ready:
            self._init_zones((w, h))
        if self._heatmap is None:
            self._heatmap = np.zeros((h, w), dtype=np.float32)

        # ── 1. Detect ────────────────────────────────────────────────────
        results = self.model(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=[self.person_class_id],
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(results)

        # ── 2. Track ─────────────────────────────────────────────────────
        detections = self.tracker.update_with_detections(detections)

        # ── 3. Heatmap ───────────────────────────────────────────────────
        if len(detections) > 0:
            centroids = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            self._update_heatmap(centroids, (h, w))

        # ── 4. Zone counting ─────────────────────────────────────────────
        zone_counts: dict[str, int] = {}
        for zone_cfg, poly_zone in zip(ZONES, self.polygon_zones):
            mask = poly_zone.trigger(detections=detections)
            zone_counts[zone_cfg["name"]] = int(mask.sum())

        total_count = len(detections)

        # ── 5. Annotate ──────────────────────────────────────────────────
        annotated = frame.copy()

        # Heatmap blend as background layer
        annotated = self.get_heatmap_overlay(annotated)

        # Zone fills
        for zone_annotator in self.zone_annotators:
            annotated = zone_annotator.annotate(scene=annotated)

        # Traces (movement paths)
        annotated = self.trace_annotator.annotate(scene=annotated, detections=detections)

        # Bounding boxes
        annotated = self.box_annotator.annotate(scene=annotated, detections=detections)

        # Labels: "ID #<tracker_id>"
        if detections.tracker_id is not None:
            labels = [f"ID #{tid}" for tid in detections.tracker_id]
        else:
            labels = []
        annotated = self.label_annotator.annotate(
            scene=annotated, detections=detections, labels=labels
        )

        # Frame counter overlay
        self.frame_count += 1
        cv2.putText(
            annotated,
            f"People: {total_count}  |  Frame: {self.frame_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # ── 6. History ───────────────────────────────────────────────────
        self.total_count_history.append(total_count)
        for name, cnt in zone_counts.items():
            self.zone_count_history[name].append(cnt)

        metrics = {
            "total_count": total_count,
            "zone_counts": zone_counts,
            "frame_index": self.frame_count,
        }
        return annotated, metrics

    # ─────────────────────────────────────────────────────────────────────
    def reset(self):
        """Reset all state — call before processing a new video."""
        self.tracker = sv.ByteTrack(
            track_activation_threshold=TRACK_THRESH,
            lost_track_buffer=TRACK_BUFFER,
            minimum_matching_threshold=MATCH_THRESH,
            frame_rate=FRAME_RATE,
        )
        self._heatmap = None
        self._zones_ready = False
        self.polygon_zones = []
        self.zone_annotators = []
        self.frame_count = 0
        self.total_count_history = []
        self.zone_count_history = {z["name"]: [] for z in ZONES}
