import supervision as sv
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Import models
from mlrepo.config.config import BASE_CONFIDENCE_LEVEL, LABEL_CONFIDENCE_LEVELS, BALL_ID, LEFT_ANKLE_IDX, PLAYER_ID, RIGHT_ANKLE_IDX
from mlrepo.courts import NCAABasketballCourt
from mlrepo.courts.annotate import draw_court_birds_eye_view, draw_paths_on_court, draw_point_labels
from mlrepo.models import PlayerModel, KeypointModel, PoseModel
from mlrepo.utils.transformer import ViewTransformer

# Annotator setup (remain the same)
player_ellipsis_annotator = sv.EllipseAnnotator(
    color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700', "#00C234"]),
    thickness=2
)

player_label_annotator = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700', '#00C234']),
    text_color=sv.Color.from_hex("#000000"),
    text_position=sv.Position.BOTTOM_CENTER
)

triangle_annotator = sv.TriangleAnnotator(
    color=sv.Color.from_hex("#FFD700"),
    base=20, height=17
)

# Resolve repository root (two levels up from this file) and define paths
REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIDEO_PATH = str(REPO_ROOT / "src" / "mlrepo" / "test_footage" / "florida1.mp4")
TARGET_DIR = REPO_ROOT / "test_footage_results"
TARGET_DIR.mkdir(parents=True, exist_ok=True)
TARGET_VIDEO_PATH = str(TARGET_DIR / "florida1_old_code.mp4")

# Initialize ViewTransformer ONCE before the loop
CONFIG = NCAABasketballCourt()
num_court_vertices = len(CONFIG.vertices)

# Initialize models
PLAYER_MODEL = PlayerModel()
KEYPOINT_MODEL = KeypointModel()
POSE_MODEL = PoseModel()

initial_source = np.array(CONFIG.vertices[:4], dtype=np.float32)
initial_target = np.zeros((4, 2), dtype=np.float32)
view_transformer = ViewTransformer(source=initial_source, target=initial_target)

# Initialize tracking algorithm for player detections
tracker = sv.ByteTrack()
tracker.reset()

# Ensure source exists and can be opened before processing
if not Path(SOURCE_VIDEO_PATH).exists():
    raise FileNotFoundError(
        f"Video not found at {SOURCE_VIDEO_PATH!r}. "
        f"Place sample.mp4 in {REPO_ROOT / 'test_footage'} or update the path."
    )
try:
    video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
except Exception as e:
    raise RuntimeError(f"Could not open video at {SOURCE_VIDEO_PATH!r}: {e}")

video_sink = sv.VideoSink(TARGET_VIDEO_PATH, video_info=video_info)
frame_generator = sv.get_video_frames_generator(SOURCE_VIDEO_PATH)

with video_sink:
    for frame in tqdm(frame_generator, total=video_info.total_frames):
        # 1. Player Detection
        predicted_players_result = PLAYER_MODEL.predict(frame, conf=BASE_CONFIDENCE_LEVEL)[0]
        predicted_players_detections = sv.Detections.from_ultralytics(predicted_players_result)
    
        # 2. Keypoint Detection
        predicted_key_points_result = KEYPOINT_MODEL.predict(frame, conf=0.3)[0]
        predicted_key_points_detections = sv.KeyPoints.from_ultralytics(predicted_key_points_result)
        
        # 3. Pose Estimation (for accurate player ground contact)
        predicted_poses_result = POSE_MODEL.predict(frame, conf=0.5)[0] 
        predicted_poses = sv.KeyPoints.from_ultralytics(predicted_poses_result)

        # 4. Filter and Track Players
        player_confidence_mask = [
            confidence >= LABEL_CONFIDENCE_LEVELS.get(class_id, BASE_CONFIDENCE_LEVEL)
            for class_id, confidence in zip(predicted_players_detections.class_id, predicted_players_detections.confidence)
        ]
        predicted_players_detections = predicted_players_detections[player_confidence_mask]

        ball_detections = predicted_players_detections[predicted_players_detections.class_id == BALL_ID]
        all_detections = predicted_players_detections[predicted_players_detections.class_id != BALL_ID]
        player_detections = predicted_players_detections[predicted_players_detections.class_id == PLAYER_ID]
        all_detections = tracker.update_with_detections(all_detections)

        labels = [f"#{tracker_id}" for tracker_id in all_detections.tracker_id]

        # 5. Homography Update (Court Keypoints)
        mask = predicted_key_points_detections.confidence[0] > 0.5
        frame_reference_points = predicted_key_points_detections.xy[0][mask]
        frame_reference_key_points = sv.KeyPoints(xy=frame_reference_points[np.newaxis, ...])
        detected_indices = np.where(mask)[0]

        # Ensure source is a NumPy array before masking
        court_reference_points = np.array(CONFIG.vertices, dtype=np.float32)[mask]

        view_transformer.update_matrix(
            source=court_reference_points,
            target=frame_reference_points,
        )
        
        court_all_points = np.array(CONFIG.vertices, dtype=np.float32)
        frame_all_points_ideal = view_transformer.transform_points(court_all_points) 

        final_frame_points = frame_all_points_ideal.copy() 
        final_frame_points[detected_indices] = frame_reference_points

        # 6. Draw the Bird's-Eye View Court
        court = draw_court_birds_eye_view(config=CONFIG, padding=0)

        # 7. Draw Players on Court (Using Pose Estimation)
        if len(player_detections) > 0:
            player_ground_points = []
            
            num_players = len(player_detections)
            num_poses = predicted_poses.xy.shape[0] if predicted_poses.xy.ndim == 3 else 0
            
            # Match detected players to poses (assuming same order for simplicity)
            if num_players == num_poses:
                all_keypoints_xy = predicted_poses.xy 

                for i in range(num_players):
                    person_keypoints = all_keypoints_xy[i]
                    
                    # Safety check for keypoint visibility/detection
                    if person_keypoints.shape[0] > max(LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX):
                        left_ankle = person_keypoints[LEFT_ANKLE_IDX]
                        right_ankle = person_keypoints[RIGHT_ANKLE_IDX]

                        # Calculate midpoint X, and use the lowest Y (closest to ground)
                        midpoint_x = (left_ankle[0] + right_ankle[0]) / 2.0
                        ground_y = max(left_ankle[1], right_ankle[1])
                        player_ground_points.append([midpoint_x, ground_y])
                
                if player_ground_points:
                    frame_player_xy = np.array(player_ground_points, dtype=np.float32)
                else:
                    # Fallback if pose extraction fails (e.g., all feet are occluded)
                    frame_player_xy = player_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)

            else:
                # Fallback if pose/detection counts don't match
                frame_player_xy = player_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)

            # Transform the accurate ground points to CM coordinates
            court_player_xy = view_transformer.transform_points(frame_player_xy)
        annotated_frame = frame.copy()

        # 8. Annotate Frame
        annotated_frame = player_ellipsis_annotator.annotate(annotated_frame, all_detections)
        annotated_frame = triangle_annotator.annotate(annotated_frame, ball_detections)
        annotated_frame = player_label_annotator.annotate(annotated_frame, all_detections, labels=labels)

        annotated_frame = draw_point_labels(
            annotated_frame,
            final_frame_points[detected_indices],
            detected_indices,
            color=(0, 255, 0)
        )
        
        # 9. Overlay Bird's-Eye View
        court_height, court_width, _ = court.shape
        frame_height, frame_width, _ = annotated_frame.shape

        OFFSET_X = 10
        OFFSET_Y = 10

        row_start = OFFSET_Y
        row_end = OFFSET_Y + court_height
        col_start = OFFSET_X
        col_end = OFFSET_X + court_width

        if row_end <= frame_height and col_end <= frame_width:
            annotated_frame[row_start:row_end, col_start:col_end] = court
        else:
            print(f"Warning: Court visualization ({court_width}x{court_height}) is larger than the frame ({frame_width}x{frame_height}). Skipping overlay.")

        video_sink.write_frame(annotated_frame)
