from pathlib import Path
from tqdm import tqdm
import supervision as sv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mlrepo.config.config import BASE_CONFIDENCE_LEVEL, PLAYER_ID
from mlrepo.models import NumberClassifierModel, PlayerModel, PoseModel

"""
This file is Step 1 in our player/team assignment algorithm.
"""

STRIDE = 30
PLAYER_ID = 2

PLAYER_MODEL = PlayerModel()
POSE_MODEL = PoseModel()
NUMBER_MODEL = NumberClassifierModel()

# Resolve repository root (two levels up from this file) and define paths
REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIDEO_PATH = str(REPO_ROOT / "src" / "mlrepo" / "test_footage" / "sample.mp4")

def draw_number_on_image(image: Image.Image, number: int, color=(255, 0, 0)):
    """
    Draws the predicted jersey number on the image.
    """
    draw = ImageDraw.Draw(image)

    try:
        # Default PIL font; replace with a TTF if you want
        font = ImageFont.load_default()
    except Exception:
        font = None

    text = str(number)
    draw.text((5, 5), text, fill=color, font=font)
    return image

def extract_torso_from_keypoints(keypoints, image):
    """
    Extracts torso region using shoulders + hips keypoints.
    keypoints: (17, 3)
    image: PIL Image
    """
    ls = keypoints[5][:2]  # Left shoulder
    rs = keypoints[6][:2]  # Right shoulder
    lh = keypoints[11][:2] # Left hip
    rh = keypoints[12][:2] # Right hip

    pts = np.array([ls, rs, lh, rh])

    x_min = int(pts[:, 0].min())
    x_max = int(pts[:, 0].max())
    y_min = int(pts[:, 1].min())
    y_max = int(pts[:, 1].max())

    # Padding for cleaner jersey crop
    pad = 10
    x_min = max(x_min - pad, 0)
    y_min = max(y_min - pad, 0)
    x_max = min(x_max + pad, image.width)
    y_max = min(y_max + pad, image.height)

    torso_crop = image.crop((x_min, y_min, x_max, y_max))
    return torso_crop

def get_player_crops(source_video_path: str):
    frame_generator = sv.get_video_frames_generator(source_video_path, stride=STRIDE)
    crops = []
    torso_crops = []

    for frame in tqdm(frame_generator, desc='crops'):
        result = PLAYER_MODEL.predict(frame, conf=BASE_CONFIDENCE_LEVEL)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = detections.with_nms(threshold=0.5, class_agnostic=True)
        detections = detections[detections.class_id == PLAYER_ID]

        crops += [
            sv.crop_image(frame, xyxy)
            for xyxy
            in detections.xyxy
        ]

        # Iterate through each crop and extract torso region with pose model
        for crop in crops:
            if isinstance(crop, np.ndarray):
                crop = Image.fromarray(crop[..., ::-1])  # BGR → RGB

            pose_result = POSE_MODEL.predict(crop, conf=BASE_CONFIDENCE_LEVEL, verbose=False, imgsz=320)[0]

            if len(pose_result.keypoints) == 0:
                print(f"⚠️ skipping")
                continue

            keypoints = pose_result.keypoints[0].data.cpu().numpy()[0]  # (17,3)
            torso = extract_torso_from_keypoints(keypoints, crop)

            jersey_number, confidence = None, 0
            result = NUMBER_MODEL.predict(torso, conf=0.90)[0]
            top_idx = result.probs.top1
            confidence = float(result.probs.top1conf)

            if confidence >= 0.90:
                jersey_number = NUMBER_MODEL._model.names[top_idx]
                annotated_torso = draw_number_on_image(torso.copy(), jersey_number)
                torso_crops.append(annotated_torso)
    return torso_crops

if __name__ == "__main__":
    crops = get_player_crops(SOURCE_VIDEO_PATH)
    sv.plot_images_grid(crops, grid_size=(10,10))
