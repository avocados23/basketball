import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional
from collections import defaultdict, deque
from scipy.signal import savgol_filter

# --- 1. CONFIGURATION & IMPORTS ---
from mlrepo.config.config import (
    BASE_CONFIDENCE_LEVEL, LABEL_CONFIDENCE_LEVELS, 
    BALL_ID, PLAYER_ID, LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX
)
from mlrepo.courts import NCAABasketballCourt
from mlrepo.courts.annotate import draw_court_birds_eye_view, draw_point_labels
from mlrepo.models import PlayerModel, KeypointModel, PoseModel
from mlrepo.utils.transformer import ViewTransformer

# --- 2. SMOOTHED PATH DRAWING FUNCTION ---

def draw_paths_on_court(
    config: NCAABasketballCourt,
    paths: List[np.ndarray],
    color: sv.Color = sv.Color.WHITE,
    thickness: int = 2,
    padding: int = 0,
    scale: float = 0.1,
    court: Optional[np.ndarray] = None,
    window_length: int = 7,
    polyorder: int = 2
) -> np.ndarray:
    """
    Draws paths smoothed by Savitzky-Golay filter on the court.
    Includes the Y-flip logic to match coordinate conventions.
    """
    if court is None:
        court = draw_court_birds_eye_view(config=config, padding=padding, scale=scale)
    
    court_width_scaled = int(config.width * scale)

    for path in paths:
        if len(path) < 2:
            continue

        # Dynamic window size: must be odd and > polyorder
        curr_window = window_length
        if len(path) <= window_length:
            curr_window = len(path) if len(path) % 2 == 1 else len(path) - 1
        
        # Apply Savitzky-Golay Smoothing
        if curr_window > polyorder:
            try:
                smoothed_path = savgol_filter(path, window_length=curr_window, polyorder=polyorder, axis=0)
            except:
                smoothed_path = path
        else:
            smoothed_path = path

        # Coordinate Transformation (Vectorized)
        path_scaled = smoothed_path * scale
        x_final = (path_scaled[:, 0] + padding).astype(int)
        y_unflipped = path_scaled[:, 1]
        y_final = (court_width_scaled - y_unflipped + padding).astype(int)

        # Draw smooth line segments
        pts = np.column_stack((x_final, y_final)).reshape((-1, 1, 2))
        cv2.polylines(court, [pts], isClosed=False, color=color.as_bgr(), 
                      thickness=thickness, lineType=cv2.LINE_AA)

    return court

# --- 3. MAIN PROCESSING SCRIPT ---

# Paths and Setup
REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIDEO_PATH = str(REPO_ROOT / "src" / "mlrepo" / "test_footage" / "sample.mp4")
TARGET_DIR = REPO_ROOT / "test_footage_results"
TARGET_DIR.mkdir(parents=True, exist_ok=True)
TARGET_VIDEO_PATH = str(TARGET_DIR / "inferenced_smoothed.mp4")

# Initialize Models
PLAYER_MODEL = PlayerModel()
KEYPOINT_MODEL = KeypointModel()
POSE_MODEL = PoseModel()
CONFIG = NCAABasketballCourt()

# View Transformer Setup
initial_source = np.array(CONFIG.vertices[:4], dtype=np.float32)
initial_target = np.zeros((4, 2), dtype=np.float32)
view_transformer = ViewTransformer(source=initial_source, target=initial_target)

# Tracking & History
tracker = sv.ByteTrack()
track_history = defaultdict(lambda: deque(maxlen=30)) # Stores last 30 frames of movement

# Annotators
player_ellipsis_annotator = sv.EllipseAnnotator(
    color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700', "#00C234"]),
    thickness=2
)
player_label_annotator = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700', '#00C234']),
    text_color=sv.Color.from_hex("#000000"),
    text_position=sv.Position.BOTTOM_CENTER
)
triangle_annotator = sv.TriangleAnnotator(color=sv.Color.from_hex("#FFD700"), base=20, height=17)

POSE_KEYPOINT_COLOR = (0, 140, 255)
POSE_KEYPOINT_RADIUS = 3
POSE_KEYPOINT_CONFIDENCE = 0.3
POSE_MATCH_IOU_THRESHOLD = 0.0
POSE_SKELETON_EDGES = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (5, 11), (6, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 12),
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (3, 5), (4, 6),
]

# Video Processing
video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
frame_generator = sv.get_video_frames_generator(SOURCE_VIDEO_PATH)

with sv.VideoSink(TARGET_VIDEO_PATH, video_info=video_info) as sink:
    for frame in tqdm(frame_generator, total=video_info.total_frames):
        
        # 1. Detections
        results_players = PLAYER_MODEL.predict(frame, conf=BASE_CONFIDENCE_LEVEL)[0]
        detections = sv.Detections.from_ultralytics(results_players)

        results_pose = POSE_MODEL.predict(frame, conf=0.5)[0]
        pose_keypoints = sv.KeyPoints.from_ultralytics(results_pose)
        pose_boxes = np.empty((0, 4), dtype=np.float32)
        if results_pose.boxes is not None and results_pose.boxes.xyxy is not None:
            raw_pose_boxes = results_pose.boxes.xyxy
            pose_boxes = raw_pose_boxes.cpu().numpy() if hasattr(raw_pose_boxes, "cpu") else np.array(raw_pose_boxes)
        
        results_keypoints = KEYPOINT_MODEL.predict(frame, conf=0.3)[0]
        keypoints_detections = sv.KeyPoints.from_ultralytics(results_keypoints)

        # 2. Filter & Track
        player_mask = [
            conf >= LABEL_CONFIDENCE_LEVELS.get(cls, BASE_CONFIDENCE_LEVEL)
            for cls, conf in zip(detections.class_id, detections.confidence)
        ]
        detections = detections[player_mask]
        
        ball_detections = detections[detections.class_id == BALL_ID]
        player_detections = detections[detections.class_id == PLAYER_ID]
        tracked_players = tracker.update_with_detections(player_detections)
        pose_to_draw = set()
        if pose_keypoints.xy is not None and pose_keypoints.xy.ndim == 3:
            player_xyxy = player_detections.xyxy if len(player_detections) > 0 else np.empty((0, 4), dtype=np.float32)
            has_pose_boxes = pose_boxes.shape[0] > 0
            has_player_boxes = player_xyxy.shape[0] > 0

            if has_pose_boxes and has_player_boxes:
                num_poses = min(pose_keypoints.xy.shape[0], pose_boxes.shape[0])
                pose_boxes = pose_boxes[:num_poses]

                box_a = pose_boxes[:, None, :]
                box_b = player_xyxy[None, :, :]

                inter_x1 = np.maximum(box_a[..., 0], box_b[..., 0])
                inter_y1 = np.maximum(box_a[..., 1], box_b[..., 1])
                inter_x2 = np.minimum(box_a[..., 2], box_b[..., 2])
                inter_y2 = np.minimum(box_a[..., 3], box_b[..., 3])

                inter_w = np.maximum(0.0, inter_x2 - inter_x1)
                inter_h = np.maximum(0.0, inter_y2 - inter_y1)
                inter_area = inter_w * inter_h

                area_a = (box_a[..., 2] - box_a[..., 0]) * (box_a[..., 3] - box_a[..., 1])
                area_b = (box_b[..., 2] - box_b[..., 0]) * (box_b[..., 3] - box_b[..., 1])
                union_area = area_a + area_b - inter_area
                iou = inter_area / np.maximum(union_area, 1e-6)

                best_pose_for_track = iou.argmax(axis=0)
                best_iou_for_track = iou[best_pose_for_track, np.arange(iou.shape[1])]

                for pose_idx, pose_iou in zip(best_pose_for_track, best_iou_for_track):
                    if pose_iou >= POSE_MATCH_IOU_THRESHOLD:
                        pose_to_draw.add(int(pose_idx))

        # 3. Homography Update
        kp_mask = keypoints_detections.confidence[0] > 0.5
        frame_ref_pts = keypoints_detections.xy[0][kp_mask]
        court_ref_pts = np.array(CONFIG.vertices, dtype=np.float32)[kp_mask]
        detected_indices = np.where(kp_mask)[0]

        if len(frame_ref_pts) >= 4 and keypoints_detections.confidence is not None:
            view_transformer.update_matrix(source=court_ref_pts, target=frame_ref_pts)

        # 4. Create Birds-Eye View
        court_img = draw_court_birds_eye_view(config=CONFIG, padding=0, scale=0.1)

        # 5. Path Management & Drawing
        if len(tracked_players) > 0:
            # Get ground points from bounding boxes
            frame_player_xy = tracked_players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            court_player_xy = view_transformer.transform_points(frame_player_xy)

            current_paths_to_draw = []
            for tid, pt in zip(tracked_players.tracker_id, court_player_xy):
                track_history[tid].append(pt)
                current_paths_to_draw.append(np.array(track_history[tid]))

            court_img = draw_paths_on_court(
                config=CONFIG,
                paths=current_paths_to_draw,
                court=court_img,
                padding=0,
                scale=0.1
            )

        # 6. Final Frame Annotation
        annotated_frame = frame.copy()
        labels = [f"#{tid}" for tid in tracked_players.tracker_id]
        
        annotated_frame = player_ellipsis_annotator.annotate(annotated_frame, tracked_players)
        annotated_frame = triangle_annotator.annotate(annotated_frame, ball_detections)
        if pose_keypoints.xy is not None and pose_keypoints.xy.ndim == 3:
            conf = pose_keypoints.confidence
            pose_indices = range(pose_keypoints.xy.shape[0])
            if pose_to_draw:
                pose_indices = [idx for idx in pose_to_draw if idx < pose_keypoints.xy.shape[0]]
            for person_idx in pose_indices:
                person_keypoints = pose_keypoints.xy[person_idx]
                person_conf = conf[person_idx] if conf is not None else None
                for a_idx, b_idx in POSE_SKELETON_EDGES:
                    if a_idx >= len(person_keypoints) or b_idx >= len(person_keypoints):
                        continue
                    if person_conf is not None:
                        if person_conf[a_idx] < POSE_KEYPOINT_CONFIDENCE:
                            continue
                        if person_conf[b_idx] < POSE_KEYPOINT_CONFIDENCE:
                            continue
                    ax, ay = person_keypoints[a_idx]
                    bx, by = person_keypoints[b_idx]
                    if np.isnan(ax) or np.isnan(ay) or np.isnan(bx) or np.isnan(by):
                        continue
                    cv2.line(
                        annotated_frame,
                        (int(ax), int(ay)),
                        (int(bx), int(by)),
                        POSE_KEYPOINT_COLOR,
                        thickness=2
                    )
                for kp_idx, (x, y) in enumerate(person_keypoints):
                    if person_conf is not None and person_conf[kp_idx] < POSE_KEYPOINT_CONFIDENCE:
                        continue
                    if np.isnan(x) or np.isnan(y):
                        continue
                    cv2.circle(
                        annotated_frame,
                        (int(x), int(y)),
                        POSE_KEYPOINT_RADIUS,
                        POSE_KEYPOINT_COLOR,
                        thickness=-1
                    )
        annotated_frame = player_label_annotator.annotate(annotated_frame, tracked_players, labels=labels)

        # 7. Overlay Court on Frame
        c_h, c_w, _ = court_img.shape
        # Top-left corner with 10px offset
        annotated_frame[10:10+c_h, 10:10+c_w] = court_img

        sink.write_frame(annotated_frame)
