# Individual confidence levels we want for each class

BASE_CONFIDENCE_LEVEL = 0.5

LABEL_CONFIDENCE_LEVELS = {
    0: 0.7, # Basketball
    1: 0.7, # Net
    2: 0.65, # Player
    3: 0.6 # Referee
}

BALL_ID = 0
PLAYER_ID = 2

# COCO Keypoint Indices for Feet (Left Ankle=15, Right Ankle=16)
LEFT_ANKLE_IDX = 15
RIGHT_ANKLE_IDX = 16