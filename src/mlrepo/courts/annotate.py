from collections import deque
from typing import Optional, List
import cv2
import numpy as np
import supervision as sv
from scipy.signal import savgol_filter
from .NCAABasketballCourt import NCAABasketballCourt

# Define curved edges
three_point_edges = {
    # Near basket 3PT arc
    (7,13), (8,13), (13,7), (13,8),
    # Far basket 3PT arc
    (24,19), (25,19), (19,24), (19,25)
}

free_throw_edges = {
    # Near side free-throw circle
    (9,13), (11,13), (13,9), (13,11),
    # Far side free-throw circle
    (21,19), (23,19), (19,21), (19,23)
}

def split_true_runs(mask: np.ndarray, coords: np.ndarray) -> List[np.ndarray]:
    """
    Splits coordinates into separate arrays based on a boolean mask.
    This prevents the filter from connecting points across tracking gaps (occlusions).
    """
    mask = mask.squeeze()
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    # If the jump between indices is > 1, it indicates a gap in tracking
    splits = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, splits)
    return [coords[g] for g in groups]

def get_smoothed_point(history_buffer: deque, window_length: int = 7, polyorder: int = 2) -> np.ndarray:
    """
    Calculates the smoothed position of the most recent detection using Savitzky-Golay.
    """
    coords = np.array(history_buffer)
    mask = np.linalg.norm(coords, axis=1) > 0
    runs = split_true_runs(mask, coords)
    
    if not runs:
        return None
        
    latest_run = runs[-1]
    
    if len(latest_run) >= window_length:
        try:
            smooth_x = savgol_filter(latest_run[:, 0], window_length, polyorder)[-1]
            smooth_y = savgol_filter(latest_run[:, 1], window_length, polyorder)[-1]
            return np.array([smooth_x, smooth_y])
        except:
            return latest_run[-1]
    
    return latest_run[-1]

def draw_smoothed_points_on_court(
    config: NCAABasketballCourt,
    xy: np.ndarray,
    court: np.ndarray,
    face_color: sv.Color = sv.Color.RED,
    edge_color: sv.Color = sv.Color.BLACK,
    radius: int = 6,
    thickness: int = 2,
    padding: int = 0,
    scale: float = 0.1
) -> np.ndarray:
    """
    Draws points with the necessary Y-flip for the birds-eye view.
    """
    court_width_scaled = int(config.width * scale) 

    for point in xy:
        x_scaled = int(point[0] * scale) + padding
        y_scaled_unflipped = int(point[1] * scale)
        y_flipped = court_width_scaled - y_scaled_unflipped
        y_final = y_flipped + padding
        
        center = (x_scaled, y_final)
        
        cv2.circle(court, center, radius, face_color.as_bgr(), -1)
        cv2.circle(court, center, radius, edge_color.as_bgr(), thickness)
    return court

def draw_court_birds_eye_view(config: NCAABasketballCourt, scale: float = 0.1, padding: int = 30) -> np.ndarray:
    """
    Creates a bird's eye view image of the basketball court based on vertices and edges.
    
    Args:
        config: NCAABasketballCourt instance with vertices and edges
        scale: Scale factor for the output image (default 0.3 means ~858x457 pixels)
        padding: Padding in pixels around the court (default 30)
    
    Returns:
        numpy array representing the court image
    """
    # Get court dimensions
    court_length = config.length  # 2865 cm
    court_width = config.width    # 1524 cm
    
    # Calculate output image dimensions with padding
    img_width = int(court_length * scale) + (2 * padding)
    img_height = int(court_width * scale) + (2 * padding)
    
    # Create black canvas
    court_image = np.ones((img_height, img_width, 3), dtype=np.uint8) * 0  # Black background
    
    # Get vertices and scale them
    vertices = np.array(config.vertices, dtype=np.float32)
    vertices_scaled = vertices * scale
    
    # Add padding offset and convert to image coordinates (flip Y-axis)
    vertices_img = vertices_scaled.copy()
    vertices_img[:, 0] += padding  # Add X padding
    vertices_img[:, 1] = img_height - vertices_img[:, 1] - padding  # Flip Y and add padding
    
    # Draw straight edges FIRST (so they appear behind vertices)
    for edge in config.edges:
        # Check if this edge should be curved
        if edge in three_point_edges or (edge[1], edge[0]) in three_point_edges:
            continue
        if edge in free_throw_edges or (edge[1], edge[0]) in free_throw_edges:
            continue
        
        pt1_idx, pt2_idx = edge
        pt1 = tuple(vertices_img[pt1_idx].astype(int))
        pt2 = tuple(vertices_img[pt2_idx].astype(int))
        cv2.line(court_image, pt1, pt2, color=(255, 255, 255), thickness=2)
    
    # Draw 3-point arc on NEAR basket (left side)
    basket_near = vertices_img[6].astype(int)
    radius_3pt_scaled = int(config.three_point_radius * scale)
    
    pt7 = vertices_img[7]
    pt8 = vertices_img[8]
    
    angle_7 = np.degrees(np.arctan2(pt7[1] - basket_near[1], pt7[0] - basket_near[0]))
    angle_8 = np.degrees(np.arctan2(pt8[1] - basket_near[1], pt8[0] - basket_near[0]))
    
    cv2.ellipse(court_image, 
        center=tuple(basket_near),
        axes=(radius_3pt_scaled, radius_3pt_scaled),
        angle=0,
        startAngle=angle_8,
        endAngle=angle_7,
        color=(255, 255, 255),
        thickness=2)
    
    # Draw 3-point arc on FAR basket (right side)
    basket_far = vertices_img[32].astype(int)

    pt24 = vertices_img[24]
    pt25 = vertices_img[25]

    angle_24 = np.degrees(np.arctan2(pt24[1] - basket_far[1], pt24[0] - basket_far[0]))
    angle_25 = np.degrees(np.arctan2(pt25[1] - basket_far[1], pt25[0] - basket_far[0]))

    # Normalize angles to ensure we draw the shorter arc
    if angle_24 - angle_25 > 180:
        angle_24 -= 360
    elif angle_25 - angle_24 > 180:
        angle_25 -= 360

    cv2.ellipse(court_image, 
                center=tuple(basket_far),
                axes=(radius_3pt_scaled, radius_3pt_scaled),
                angle=0,  # Change back to 0
                startAngle=angle_25,
                endAngle=angle_24,
                color=(255, 255, 255),
                thickness=2)
    
    # Draw free-throw circle arc on NEAR side (left)
    ft_center_near = vertices_img[10].astype(int)  # Vertex 10: FT line midpoint
    radius_ft_scaled = int((config.ft_circle_diameter / 2) * scale)  # 183 cm radius
    
    pt9 = vertices_img[9]
    pt11 = vertices_img[11]
    
    angle_9 = np.degrees(np.arctan2(pt9[1] - ft_center_near[1], pt9[0] - ft_center_near[0]))
    angle_11 = np.degrees(np.arctan2(pt11[1] - ft_center_near[1], pt11[0] - ft_center_near[0]))
    
    cv2.ellipse(court_image, 
                center=tuple(ft_center_near),
                axes=(radius_ft_scaled, radius_ft_scaled),
                angle=0,
                startAngle=angle_11,
                endAngle=angle_9,
                color=(255, 255, 255),
                thickness=2)
    
    # Draw free-throw circle arc on FAR side (right) - SWAPPED ANGLES
    ft_center_far = vertices_img[22].astype(int)  # Vertex 22: Far FT line midpoint
    
    pt21 = vertices_img[21]
    pt23 = vertices_img[23]
    
    angle_21 = np.degrees(np.arctan2(pt21[1] - ft_center_far[1], pt21[0] - ft_center_far[0]))
    angle_23 = np.degrees(np.arctan2(pt23[1] - ft_center_far[1], pt23[0] - ft_center_far[0]))
    
    cv2.ellipse(court_image, 
                center=tuple(ft_center_far),
                axes=(radius_ft_scaled, radius_ft_scaled),
                angle=180,
                startAngle=angle_23,  # SWAPPED
                endAngle=angle_21,    # SWAPPED
                color=(255, 255, 255),
                thickness=2)
    
    # Draw vertices as circles ON TOP of edges
    # for vertex in vertices_img:
    #     cv2.circle(court_image, tuple(vertex.astype(int)), radius=5, color=(255, 0, 0), thickness=-1)
    
    # Draw vertex labels ON TOP
    # for idx, vertex in enumerate(vertices_img):
    #     pos = tuple((vertex + np.array([8, -8])).astype(int))
    #     cv2.putText(court_image, str(idx), pos, cv2.FONT_HERSHEY_SIMPLEX, 
    #                0.35, (255, 255, 0), 1, cv2.LINE_AA)
    
    return court_image

def draw_points_on_court(
    config: NCAABasketballCourt,
    xy: np.ndarray,
    face_color: sv.Color = sv.Color.RED,
    edge_color: sv.Color = sv.Color.BLACK,
    radius: int = 10,
    thickness: int = 2,
    padding: int = 30,
    scale: float = 0.1,
    court: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Draws points on a basketball court, ensuring the Y-axis (width) is flipped 
    to match the image convention (Y down).
    """
    if court is None:
        # NOTE: Make sure draw_court_birds_eye_view correctly uses scale/padding defaults!
        court = draw_court_birds_eye_view(
            config=config,
            padding=padding,
            scale=scale
        )
    
    # 1. Calculate the scaled height of the CM area (the flip reference)
    court_width_scaled = int(config.width * scale) 

    for point in xy: # point[0] is X_CM (Length), point[1] is Y_CM (Width)
        
        # 2. X transformation (Horizontal/Length) - Standard
        x_scaled = int(point[0] * scale) + padding
        
        # 3. Y transformation (Vertical/Width) - Apply the Flip
        # The coordinates are flipped by subtracting the scaled Y value from the 
        # total scaled height of the court area, and then adding the padding.
        y_scaled_unflipped = int(point[1] * scale)
        y_flipped = court_width_scaled - y_scaled_unflipped
        y_scaled_final = y_flipped + padding
        
        scaled_point = (x_scaled, y_scaled_final)
        
        cv2.circle(
            img=court,
            center=scaled_point,
            radius=radius,
            color=face_color.as_bgr(),
            thickness=-1
        )
        cv2.circle(
            img=court,
            center=scaled_point,
            radius=radius,
            color=edge_color.as_bgr(),
            thickness=thickness
        )

    return court

def draw_paths_on_court(
    config: NCAABasketballCourt,
    paths: List[np.ndarray],
    color: sv.Color = sv.Color.WHITE,
    thickness: int = 2,
    padding: int = 30,
    scale: float = 0.1,
    court: Optional[np.ndarray] = None,
    # Smoothing configuration
    window_length: int = 7,
    polyorder: int = 2,
    # Gap detection
    tracking_mask: Optional[np.ndarray] = None,  # NEW: Boolean mask of valid detections
    max_gap_distance: Optional[float] = None      # NEW: Alternative gap detection by distance
) -> np.ndarray:
    """
    Draws smoothed paths on a basketball court with proper handling of tracking gaps.
    
    Args:
        tracking_mask: Boolean array indicating valid detections (same length as path)
        max_gap_distance: If provided, splits path when consecutive points exceed this distance
    """
    if court is None:
        court = draw_court_birds_eye_view(
            config=config,
            padding=padding,
            scale=scale
        )

    court_width_scaled = int(config.width * scale)

    for path_idx, path in enumerate(paths):
        if len(path) < 2:
            continue

        # === STEP 1: Split path at tracking gaps ===
        if tracking_mask is not None:
            # Use the mask corresponding to this path
            mask = tracking_mask[path_idx] if tracking_mask.ndim > 1 else tracking_mask
            path_segments = split_true_runs(mask, path)
        elif max_gap_distance is not None:
            # Alternative: Split based on distance jumps
            path_segments = split_by_distance(path, max_gap_distance)
        else:
            # No splitting - treat entire path as one segment
            path_segments = [path]

        # === STEP 2: Smooth and draw each continuous segment ===
        for segment in path_segments:
            if len(segment) < 2:
                continue

            # Apply Savitzky-Golay smoothing
            curr_window = window_length
            if len(segment) <= window_length:
                curr_window = len(segment) if len(segment) % 2 == 1 else len(segment) - 1
            
            if curr_window > polyorder and curr_window >= 3:
                smoothed_segment = savgol_filter(
                    segment, 
                    window_length=curr_window, 
                    polyorder=polyorder, 
                    axis=0
                )
            else:
                smoothed_segment = segment

            # === STEP 3: Transform coordinates ===
            segment_scaled = smoothed_segment * scale
            x_final = (segment_scaled[:, 0] + padding).astype(int)
            y_final = (court_width_scaled - segment_scaled[:, 1] + padding).astype(int)
            
            final_pts = np.column_stack((x_final, y_final)).reshape((-1, 1, 2))

            # === STEP 4: Draw segment ===
            cv2.polylines(
                img=court,
                pts=[final_pts],
                isClosed=False,
                color=color.as_bgr(),
                thickness=thickness,
                lineType=cv2.LINE_AA
            )

    return court

def split_by_distance(coords: np.ndarray, max_distance: float) -> List[np.ndarray]:
    """
    Alternative splitting method based on distance between consecutive points.
    Useful when you don't have a boolean mask but want to detect teleportation.
    """
    if len(coords) < 2:
        return [coords] if len(coords) > 0 else []
    
    distances = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    split_indices = np.where(distances > max_distance)[0] + 1
    
    if len(split_indices) == 0:
        return [coords]
    
    return np.split(coords, split_indices)

# TODO: create function that prints text out for each player point

def draw_point_labels(frame, points, original_indices, color=(0, 255, 0)):
    """
    Draws (original_index: x, y) coordinate text next to each point.
    points: np.ndarray of shape (N, 2) - The compressed detected coordinates.
    original_indices: np.ndarray of shape (N,) - The original court index for each point.
    """
    for compressed_idx, (x, y) in enumerate(points):
        original_idx = original_indices[compressed_idx]
        text = f"{original_idx}: ({int(x)}, {int(y)})"
        
        cv2.putText(
            frame,
            text,
            (int(x) + 10, int(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return frame