from typing import Tuple, Deque
import collections
import cv2
import numpy as np
import numpy.typing as npt

# Define the size of the buffer (average over the last 10 frames)
H_BUFFER_SIZE = 10 

class ViewTransformer:
    def __init__(
            self,
            source: npt.NDArray[np.float32],  # Court CM points
            target: npt.NDArray[np.float32]   # Frame Pixel points
    ) -> None:
        """
        Initialize the ViewTransformer with source (CM) and target (Pixel) points.
        Calculates the Homography (H) and its inverse (H_inv).
        """
        # Initialize the buffer to store past Homography matrices
        self.h_buffer: Deque[npt.NDArray[np.float32]] = collections.deque(maxlen=H_BUFFER_SIZE)
        
        # Initialize the matrices
        self.m = np.identity(3, dtype=np.float32)
        self.m_inv = np.identity(3, dtype=np.float32)

        # Initial calculation to populate the buffer
        self.update_matrix(source, target)


    def update_matrix(
            self,
            source: npt.NDArray[np.float32],
            target: npt.NDArray[np.float32]
    ) -> None:
        """Calculates the new homography, adds it to the buffer, and averages."""
        if source.size < 8 or target.size < 8:
            # Need at least 4 points (8 coordinates) to compute homography
            print("Warning: Insufficient points to compute homography. Skipping update.")
            return

        if source.shape != target.shape or source.shape[1] != 2:
            raise ValueError("Source and target must be 2D and have the same shape.")

        source = source.astype(np.float32)
        target = target.astype(np.float32)
        
        # 1. Calculate H for the current frame using RANSAC (robustly)
        h_current, _ = cv2.findHomography(source, target, cv2.RANSAC, 5.0)
        
        if h_current is None:
            # If homography calculation fails for the current frame, skip update
            return

        # 2. Add the new H to the buffer
        self.h_buffer.append(h_current)
        
        # 3. Calculate the new STABLE/AVERAGED H and store it in self.m
        self.m = np.mean(self.h_buffer, axis=0).astype(np.float32)
        
        # 4. Calculate the inverse based on the STABLE H
        try:
            self.m_inv = np.linalg.inv(self.m)
        except np.linalg.LinAlgError:
            print("Warning: Inverse homography failed. Using last stable matrix.")
            # Keep the last successful self.m_inv


    def transform_points(
            self,
            points: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        if points.size == 0:
            return points

        if points.shape[1] != 2:
            raise ValueError("Points must be 2D coordinates.")

        reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)
        
        # Use the INVERSE matrix (self.m_inv) for the transformation: Frame Pixel -> Court CM
        transformed_points = cv2.perspectiveTransform(reshaped_points, self.m_inv)
    
        return transformed_points.reshape(-1, 2).astype(np.float32)

    def transform_image(
            self,
            image: npt.NDArray[np.uint8],
            resolution_wh: Tuple[int, int]
    ) -> npt.NDArray[np.uint8]:
        if len(image.shape) not in {2, 3}:
            raise ValueError("Image must be either grayscale or color.")
        
        # Uses the forward matrix (self.m) which projects Court CM -> Frame Pixel
        return cv2.warpPerspective(image, self.m, resolution_wh)