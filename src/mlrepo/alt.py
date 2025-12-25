import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict, deque
from mlrepo.config.config import (
    BASE_CONFIDENCE_LEVEL,
    BALL_ID, PLAYER_ID,
    LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX
)
from mlrepo.courts import NCAABasketballCourt
from mlrepo.courts.annotate import draw_court_birds_eye_view, draw_point_labels, draw_smoothed_points_on_court, get_smoothed_point
from mlrepo.models import PlayerModel, KeypointModel, PoseModel
from mlrepo.utils.transformer import ViewTransformer

# Path Configuration
REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIDEO_PATH = str(REPO_ROOT / "src" / "mlrepo" / "test_footage" / "florida1.mp4")
TARGET_DIR = REPO_ROOT / "test_footage_results"
TARGET_DIR.mkdir(parents=True, exist_ok=True)
TARGET_VIDEO_PATH = str(TARGET_DIR / "florida_test2.mp4")

# Initialize Models
PLAYER_MODEL = PlayerModel()
KEYPOINT_MODEL = KeypointModel()
POSE_MODEL = PoseModel()
CONFIG = NCAABasketballCourt()
tracker = sv.ByteTrack()
view_transformer = ViewTransformer(source=np.array(CONFIG.vertices[:4]), target=np.zeros((4,2)))
RIGHT_SIDE_VERTEX_START = 18
MIN_KP_FOR_SIDE_DECISION = 6
RIGHT_SIDE_RATIO_THRESHOLD = 0.6
RIGHT_SIDE_Y_OFFSET_CM = 10.0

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

vertex_annotator = sv.VertexAnnotator(
    color=sv.Color.from_hex('#FF1493'),
    radius=8
)

# Buffer for smoothing
track_history = defaultdict(lambda: deque(maxlen=15))

POSE_KEYPOINT_COLOR = (0, 140, 255)
POSE_KEYPOINT_RADIUS = 3
POSE_KEYPOINT_CONFIDENCE = 0.3
POSE_MATCH_IOU_THRESHOLD = 0.2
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

video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
frame_generator = sv.get_video_frames_generator(SOURCE_VIDEO_PATH)

with sv.VideoSink(TARGET_VIDEO_PATH, video_info=video_info) as sink:
    for frame in tqdm(frame_generator, total=video_info.total_frames):
        
        # 1. Detection & Tracking
        res_players = PLAYER_MODEL.predict(frame, conf=BASE_CONFIDENCE_LEVEL)[0]
        detections = sv.Detections.from_ultralytics(res_players)
        
        # Tracking players
        player_detections = detections[detections.class_id == PLAYER_ID]
        ball_detections = detections[detections.class_id == BALL_ID]
        tracked_players = tracker.update_with_detections(player_detections)

        # Pose estimation to get ankle positions for each player
        res_pose = POSE_MODEL.predict(frame, conf=0.5)[0]
        pose_keypoints = sv.KeyPoints.from_ultralytics(res_pose)
        pose_boxes = np.empty((0, 4), dtype=np.float32)
        if res_pose.boxes is not None and res_pose.boxes.xyxy is not None:
            raw_pose_boxes = res_pose.boxes.xyxy
            pose_boxes = raw_pose_boxes.cpu().numpy() if hasattr(raw_pose_boxes, "cpu") else np.array(raw_pose_boxes)
        
        # 2. Homography Update
        res_kp = KEYPOINT_MODEL.predict(frame, conf=0.3)[0]
        kp_detections = sv.KeyPoints.from_ultralytics(res_kp)

        has_kp = (
            kp_detections.xy is not None and
            kp_detections.xy.shape[0] > 0 and
            kp_detections.xy.shape[1] > 0 and
            kp_detections.confidence is not None
        )

        detected_indices = np.array([], dtype=int)
        frame_reference_points = np.empty((0, 2), dtype=np.float32)
        frame_reference_key_points = sv.KeyPoints(xy=np.empty((1, 0, 2), dtype=np.float32))

        # Only allow matrix update if keypoints are detected to prevent crash
        if has_kp:
            kp_mask = kp_detections.confidence[0] > 0.5
            frame_reference_points = kp_detections.xy[0][kp_mask]
            frame_reference_key_points = sv.KeyPoints(xy=frame_reference_points[np.newaxis, ...])
            detected_indices = np.where(kp_mask)[0]

            court_reference_points = np.array(CONFIG.vertices, dtype=np.float32)[kp_mask]
            
            view_transformer.update_matrix(
                source=court_reference_points, 
                target=kp_detections.xy[0][kp_mask]
            )

        court_all_points = np.array(CONFIG.vertices, dtype=np.float32)
        frame_all_points_ideal = view_transformer.transform_points(court_all_points) 
        final_frame_points = frame_all_points_ideal.copy() 
        final_frame_points[detected_indices] = frame_reference_points
        is_right_side_view = False

        if detected_indices.size >= MIN_KP_FOR_SIDE_DECISION:
            right_side_count = np.count_nonzero(detected_indices >= RIGHT_SIDE_VERTEX_START)
            right_side_ratio = right_side_count / detected_indices.size
            is_right_side_view = right_side_ratio >= RIGHT_SIDE_RATIO_THRESHOLD

        # 3. Create Court Image
        court_img = draw_court_birds_eye_view(config=CONFIG, padding=0, scale=0.1)

        # 4. Smoothed Point Processing
        if len(tracked_players) > 0:
            # Default to box anchors; replace with ankle midpoints when pose matches tracked players
            anchor_bottom_points = tracked_players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            frame_player_xy = anchor_bottom_points

            track_to_pose = [-1] * len(tracked_players)
            pose_to_track = set()
            tracked_xyxy = tracked_players.xyxy if len(tracked_players) > 0 else np.empty((0, 4), dtype=np.float32)
            has_pose_points = (
                pose_keypoints.xy is not None and
                pose_keypoints.xy.ndim == 3 and
                pose_boxes.shape[0] > 0 and
                tracked_xyxy.shape[0] > 0
            )

            if has_pose_points:
                num_poses = min(pose_keypoints.xy.shape[0], pose_boxes.shape[0])
                pose_boxes = pose_boxes[:num_poses]
                pose_xy = pose_keypoints.xy[:num_poses]

                # Compute IoU between pose boxes and tracked player boxes
                box_a = pose_boxes[:, None, :]
                box_b = tracked_xyxy[None, :, :]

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

                for track_idx, (pose_idx, pose_iou) in enumerate(zip(best_pose_for_track, best_iou_for_track)):
                    if pose_iou >= POSE_MATCH_IOU_THRESHOLD:
                        track_to_pose[track_idx] = int(pose_idx)
                        pose_to_track.add(int(pose_idx))

                ankle_points = []
                for track_idx, default_anchor in enumerate(anchor_bottom_points):
                    pose_idx = track_to_pose[track_idx]
                    if pose_idx == -1:
                        ankle_points.append(default_anchor)
                        continue

                    person_keypoints = pose_xy[pose_idx]
                    has_ankles = person_keypoints.shape[0] > max(LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX)

                    if has_ankles:
                        left_ankle = person_keypoints[LEFT_ANKLE_IDX]
                        right_ankle = person_keypoints[RIGHT_ANKLE_IDX]

                        if np.any(np.isnan(left_ankle)) or np.any(np.isnan(right_ankle)):
                            ankle_points.append(default_anchor)
                            continue

                        midpoint_x = (left_ankle[0] + right_ankle[0]) / 2.0
                        ground_y = max(left_ankle[1], right_ankle[1])
                        ankle_points.append([midpoint_x, ground_y])
                    else:
                        ankle_points.append(default_anchor)

                frame_player_xy = np.array(ankle_points, dtype=np.float32)

            court_player_xy_raw = view_transformer.transform_points(frame_player_xy)

            if is_right_side_view and court_player_xy_raw.size > 0:
                court_player_xy_raw = court_player_xy_raw.copy()
                court_player_xy_raw[:, 1] += RIGHT_SIDE_Y_OFFSET_CM

            smoothed_pts_for_frame = []

            for tid, raw_pt in zip(tracked_players.tracker_id, court_player_xy_raw):
                track_history[tid].append(raw_pt)
                smoothed_coord = get_smoothed_point(track_history[tid], window_length=7)
                if smoothed_coord is not None:
                    smoothed_pts_for_frame.append(smoothed_coord)

            court_img = draw_smoothed_points_on_court(
                config=CONFIG,
                xy=np.array(smoothed_pts_for_frame),
                court=court_img,
                padding=0,
                scale=0.1
            )

        # 5. Final Frame Annotation (NOT commented out)
        annotated_frame = frame.copy()
        labels = [f"#{tid}" for tid in tracked_players.tracker_id]
        
        annotated_frame = player_ellipsis_annotator.annotate(annotated_frame, tracked_players)
        annotated_frame = triangle_annotator.annotate(annotated_frame, ball_detections)
        if pose_keypoints.xy is not None and pose_keypoints.xy.ndim == 3:
            conf = pose_keypoints.confidence
            pose_indices = range(pose_keypoints.xy.shape[0])
            if "pose_to_track" in locals() and pose_to_track:
                pose_indices = [idx for idx in pose_to_track if idx < pose_keypoints.xy.shape[0]]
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
        # annotated_frame = vertex_annotator.annotate(annotated_frame, frame_reference_key_points)

        annotated_frame = draw_point_labels(
            annotated_frame,
            final_frame_points[detected_indices],
            detected_indices,
            color=(0, 255, 0)
        )

        # 6. Overlay the Birds-Eye Court
        c_h, c_w, _ = court_img.shape
        annotated_frame[10:10+c_h, 10:10+c_w] = court_img

        sink.write_frame(annotated_frame)
