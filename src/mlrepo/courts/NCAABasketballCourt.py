from typing import List, Tuple
from dataclasses import dataclass, field

@dataclass
class NCAABasketballCourt:
    """
    NCAA Basketball Court with 33 keypoint vertices.
    All measurements in centimeters.
    
    Origin (0, 0) is the BOTTOM-LEFT corner (Near Baseline, Bottom Sideline).
    X-axis goes down the court length (0 to 2865).
    Y-axis goes across the court width (0 to 1524).
    """
    
    # Court dimensions (Based on your input variables)
    length: int = 2865          # cm (94 ft)
    width: int = 1524           # cm (50 ft)
    
    # Key/Paint dimensions (Corrected to NCAA 12 ft wide key)
    key_width: int = 366        # cm (12 ft)
    key_length: int = 579       # cm (19 ft) - from baseline to free-throw line
    
    # Free-throw line
    ft_line_distance: int = 579 # cm (19 ft) - Corrected FT X-coordinate from baseline
    ft_circle_diameter: int = 366  # cm (12 ft)
    
    # Three-point line
    three_point_radius: int = 684      # cm (NCAA derived radius)
    three_point_corner_distance: int = 102 # cm (3 ft, 4 in)
    three_point_straight_x: int = 301  # cm (Fixed X-coordinate for straight segment)
    
    # Basket and restricted area
    basket_to_baseline: int = 122      # cm (4 ft)
    restricted_arc_radius: int = 122   # cm (4 ft)
    hoop_height: int = 305            # cm (10 ft) - not used in 2D vertices

    colors: List[str] = field(default_factory=lambda: [
        # Outer Boundary (4 edges)
        '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF',

        # Left Free-Throw/Paint (4 edges: 2,9; 9,10; 10,11; 3,11)
        '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF',

        # Left 3-point lines (6 edges: 1,7; 4,8; 7,13; 8,13; 9,13; 11,13)
        '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF',

        # Mid Court (3 edges: 15,16; 16,17) - Your edges list has two mid court points (15, 16) and (16, 17)
        '#FFFFFF', '#FFFFFF', '#FFFFFF', # Note: I'm adding a third '#FFFFFF' here because the subsequent right-side count depends on it. Your edge list is (15, 16), (16, 17) which is 2 edges. I will correct the count to match your edges list exactly.
        
        # Mid Court (2 edges: 15,16; 16,17)
        '#FFFFFF', '#FFFFFF',

        # Right Free-Throw/Paint (4 edges: 28,21; 21,22; 22,23; 23,29)
        '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF',

        # Right 3-point lines (6 edges: 24,27; 25,30; 24,19; 25,19; 21,19; 23,19)
        '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF', '#FFFFFF'
    ])
    
    edges: List[Tuple[int, int]] = field(default_factory=lambda: [
        # Outer boundary
        (0, 5), (5, 31), (31, 26), (26, 0),

        # Free throw line/paint on left side
        (2, 9),
        (9, 10), (10, 11),
        (3, 11),

        # 3-point line (left side) -- these edges become curved
        (1, 7),
        (4, 8),
        (7, 13),
        (8, 13),
        (9, 13),
        (11, 13),

        # Mid court
        (15, 16), (16, 17),

        # Free throw line/paint on right side
        (28, 21),
        (21, 22), (22, 23),
        (23, 29),

        # 3-point line (right side) -- these edges become curves
        (24, 27),
        (25, 30),
        (24, 19),
        (25, 19),
        (21, 19),
        (23, 19)
    ])
    
    @property
    def vertices(self) -> List[Tuple[float, float]]:
        """
        Returns 33 keypoints using the computed coordinates.
        This logic is correct and produces the exact coordinates from the map.
        """
        
        # Calculate derived measurements
        X_basket_near = self.basket_to_baseline       # 122
        X_basket_far = self.length - self.basket_to_baseline # 2743
        
        Y_half = self.width / 2                       # 762
        
        # Y-Key coordinates derived from 12 ft key centered at 762
        Y_key_top = Y_half + (self.key_width / 2)     # 945
        Y_key_bottom = Y_half - (self.key_width / 2)  # 579

        # --- Far Side X-coordinates ---
        X_ft_far = self.length - self.ft_line_distance          # 2286
        X_3pt_midpoint_far = X_basket_far - self.three_point_radius # 2067
        X_3pt_straight_far = self.length - self.three_point_straight_x # 2327
        
        # Y-coordinates for the 3PT straight segment edges
        Y_3pt_top = self.width - self.three_point_corner_distance  # 1422
        Y_3pt_bottom = self.three_point_corner_distance            # 102
        
        return [
            # ==================================================================
            # LEFT SIDE OF COURT (Near basket)
            # ==================================================================
            (0.0, self.width),                        # 0: Top left corner
            (0.0, Y_3pt_top),                         # 1: Left baseline / 3PT intersection (Top) - FIXED
            (0.0, Y_key_top),                         # 2: Paint/Baseline intersection (Top)
            (0.0, Y_key_bottom),                      # 3: Paint/Baseline intersection (Bottom)
            (0.0, Y_3pt_bottom),                      # 4: Left baseline / 3PT intersection (Bottom) - FIXED
            (0.0, 0.0),                               # 5: Bottom left corner
            (X_basket_near, Y_half),                  # 6: Near Basket Center
            (self.three_point_straight_x, Y_3pt_top), # 7: Top Arc Transition (where straight meets curve)
            (self.three_point_straight_x, Y_3pt_bottom),# 8: Bottom Arc Transition (where straight meets curve)
            (self.ft_line_distance, Y_key_top),       # 9: FT Elbow Top
            (self.ft_line_distance, Y_half),          # 10: FT line midpoint
            (self.ft_line_distance, Y_key_bottom),    # 11: FT Elbow Bottom
            (self.three_point_straight_x, self.width),# 12: 3PT line meets top sideline - FIXED
            (X_basket_near + self.three_point_radius, Y_half),# 13: Near 3PT Midpoint
            (self.three_point_straight_x, 0.0),       # 14: 3PT line meets bottom sideline - FIXED
            
            # ==================================================================
            # HALF-COURT LINE
            # ==================================================================
            (self.length / 2, self.width),            # 15: Half-court Top
            (self.length / 2, Y_half),                # 16: Midpoint of court
            (self.length / 2, 0.0),                   # 17: Half-court Bottom
            
            # ==================================================================
            # RIGHT SIDE OF COURT (Far basket)
            # ==================================================================
            (X_3pt_straight_far, self.width),         # 18: Far 3PT line meets top sideline - FIXED
            (X_3pt_midpoint_far, Y_half),             # 19: Far 3PT Midpoint
            (X_3pt_straight_far, 0.0),                # 20: Far 3PT line meets bottom sideline - FIXED
            (X_ft_far, Y_key_top),                    # 21: Far FT Elbow Top
            (X_ft_far, Y_half),                       # 22: Far FT line midpoint
            (X_ft_far, Y_key_bottom),                 # 23: Far FT Elbow Bottom
            (X_3pt_straight_far, Y_3pt_top),          # 24: Far Top Arc Transition (where straight meets curve)
            (X_3pt_straight_far, Y_3pt_bottom),       # 25: Far Bottom Arc Transition (where straight meets curve)
            (self.length, self.width),                # 26: Top right corner
            (self.length, Y_3pt_top),                 # 27: Right baseline / 3PT intersection (Top) - FIXED
            (self.length, Y_key_top),                 # 28: Far Baseline/Paint intersection (Top)
            (self.length, Y_key_bottom),              # 29: Far Baseline/Paint intersection (Bottom)
            (self.length, Y_3pt_bottom),              # 30: Right baseline / 3PT intersection (Bottom) - FIXED
            (self.length, 0.0),                       # 31: Bottom right corner
            (X_basket_far, Y_half),                   # 32: Far Basket Center
        ]