"""
Intermediate visualization module for debugging processing pipeline
"""

import numpy as np
import cv2
from tqdm import tqdm
import os


def get_horizontal_intermediates(img):
    """
    Get intermediate results for horizontal line detection.
    
    Returns dict with all intermediate images.
    """
    height, width = img.shape[:2]
    bottom_half = img[height//2:height, 0:width]
    
    # Gaussian blur
    blurred = cv2.GaussianBlur(bottom_half, (5, 5), 0)
    
    # Grayscale
    grayscale = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    
    # Otsu threshold
    otsu_value, otsu_thresh = cv2.threshold(grayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Canny edges
    lower_thresh = int(0.5 * otsu_value)
    upper_thresh = int(1.5 * otsu_value)
    edges = cv2.Canny(grayscale, lower_thresh, upper_thresh)
    
    # Create full-size images (pad top half with zeros)
    full_blurred = img.copy()
    full_blurred[height//2:height, 0:width] = blurred
    
    full_gray = np.zeros((height, width), dtype=np.uint8)
    full_gray[height//2:height, 0:width] = grayscale
    
    full_otsu = np.zeros((height, width), dtype=np.uint8)
    full_otsu[height//2:height, 0:width] = otsu_thresh
    
    full_edges = np.zeros((height, width), dtype=np.uint8)
    full_edges[height//2:height, 0:width] = edges
    
    return {
        'gaussian': full_blurred,
        'grayscale': cv2.cvtColor(full_gray, cv2.COLOR_GRAY2BGR),
        'otsu': cv2.cvtColor(full_otsu, cv2.COLOR_GRAY2BGR),
        'edges': cv2.cvtColor(full_edges, cv2.COLOR_GRAY2BGR)
    }


def get_vertical_hough_lines(img, foul_line_params):
    """
    Get visualization of detected Hough lines for vertical boundaries.
    Shows left lines in green, right lines in blue, with counts overlaid.
    
    Returns visualization image with Hough lines drawn.
    """
    from .detection_functions import detect_vertical_boundaries_approach1
    from .config import USE_ABSOLUTE_ANGLES
    
    height, width = img.shape[:2]
    
    if foul_line_params is None:
        # Return blank with error message
        vis = img.copy()
        cv2.putText(vis, "No foul line detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return vis
    
    # Detect vertical boundaries to get Hough lines
    angle_mode = 'from_vertical' if USE_ABSOLUTE_ANGLES else 'from_horizontal'
    left_boundary, right_boundary, edges, left_lines, right_lines = \
        detect_vertical_boundaries_approach1(img, foul_line_params, angle_mode)
    
    # Create visualization
    vis = img.copy()
    
    # Draw all left lines in GREEN
    for line_data in left_lines:
        x1, y1, x2, y2 = line_data['line']
        cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green
    
    # Draw all right lines in BLUE
    for line_data in right_lines:
        x1, y1, x2, y2 = line_data['line']
        cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue
    
    # Draw foul line in RED
    foul_y = int(foul_line_params['center_y'])
    cv2.line(vis, (0, foul_y), (width, foul_y), (0, 0, 255), 2)  # Red
    
    # Draw detection region boundaries for reference
    from .config import (
        MASTER_LINE_VERTICAL_CROP_MODE,
        MASTER_LINE_Y_TOP_CROP,
        MASTER_LINE_Y_BOTTOM_CROP,
        MASTER_LINE_PIXELS_FROM_CENTER,
        MASTER_LINE_PIXELS_FROM_BOTTOM,
        MASTER_LINE_PIXELS_ABOVE_FOUL,
        MASTER_LINE_PIXELS_BELOW_FOUL
    )
    
    if MASTER_LINE_VERTICAL_CROP_MODE == 'quarters':
        y_top_crop = int(height * MASTER_LINE_Y_TOP_CROP)
        y_bottom_crop = int(height * MASTER_LINE_Y_BOTTOM_CROP)
    elif MASTER_LINE_VERTICAL_CROP_MODE == 'pixels_from_center':
        img_center_y = height // 2
        y_top_crop = img_center_y - MASTER_LINE_PIXELS_FROM_CENTER
        y_bottom_crop = img_center_y + MASTER_LINE_PIXELS_FROM_CENTER
    elif MASTER_LINE_VERTICAL_CROP_MODE == 'pixels_from_bottom':
        y_bottom_crop = height - MASTER_LINE_PIXELS_FROM_BOTTOM
        y_top_crop = y_bottom_crop - (2 * MASTER_LINE_PIXELS_FROM_BOTTOM)
    elif MASTER_LINE_VERTICAL_CROP_MODE == 'pixels_from_foul':
        foul_y = foul_line_params['center_y']
        y_top_crop = foul_y - MASTER_LINE_PIXELS_ABOVE_FOUL
        y_bottom_crop = foul_y + MASTER_LINE_PIXELS_BELOW_FOUL
    elif MASTER_LINE_VERTICAL_CROP_MODE == 'fraction_from_bottom':
        y_bottom_crop = int(height * MASTER_LINE_Y_BOTTOM_CROP)
        y_top_crop = int(height * MASTER_LINE_Y_TOP_CROP)
    else:
        y_top_crop = height // 4
        y_bottom_crop = 3 * height // 4
    
    # Draw crop region in yellow (dashed style)
    cv2.line(vis, (0, y_top_crop), (width, y_top_crop), (0, 255, 255), 1)
    cv2.line(vis, (0, y_bottom_crop), (width, y_bottom_crop), (0, 255, 255), 1)
    
    # Draw center line in white
    mid_x = foul_line_params['center_x']
    cv2.line(vis, (mid_x, 0), (mid_x, height), (255, 255, 255), 1)
    
    # Add text overlay with counts
    cv2.putText(vis, f"Left Lines: {len(left_lines)}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(vis, f"Right Lines: {len(right_lines)}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(vis, f"Crop Mode: {MASTER_LINE_VERTICAL_CROP_MODE}", (10, 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return vis


def get_vertical_intermediates(img, foul_line_params):
    """
    Get intermediate results for vertical line detection.
    
    Returns dict with all intermediate images.
    """
    if foul_line_params is None:
        height, width = img.shape[:2]
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        return {
            'gaussian': blank,
            'grayscale': blank,
            'otsu': blank,
            'contours': blank,
            'mask': blank,
            'dilated': blank,
            'eroded': blank,
            'edges': blank
        }
    
    height, width = img.shape[:2]
    
    # Gaussian blur
    gaussian = cv2.GaussianBlur(img, (11, 11), 0)
    
    # Grayscale
    greyscale = cv2.cvtColor(gaussian, cv2.COLOR_BGR2GRAY)
    
    # Otsu threshold
    otsu_value, otsu_thresh = cv2.threshold(greyscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Contours
    contours, _ = cv2.findContours(otsu_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_center_x = width // 2
    img_center_y = height // 2
    
    filtered_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cX = int(M['m10'] / M['m00'])
                cY = int(M['m01'] / M['m00'])
                if abs(cX - img_center_x) < width * 0.25 and abs(cY - img_center_y) < height * 0.25:
                    filtered_contours.append(contour)
    
    # Visualize contours
    contour_vis = img.copy()
    cv2.drawContours(contour_vis, filtered_contours, -1, (0, 255, 0), 2)
    
    # Mask
    mask = np.zeros_like(greyscale)
    cv2.drawContours(mask, filtered_contours, -1, 255, thickness=cv2.FILLED)
    masked_greyscale = cv2.bitwise_and(greyscale, greyscale, mask=mask)
    
    # Dilation
    kernel = np.ones((9, 9), np.uint8)
    dilated = cv2.dilate(masked_greyscale, kernel, iterations=1)
    
    # Erosion
    kernel_er = np.ones((5, 5), np.uint8)
    eroded = cv2.erode(dilated, kernel_er, iterations=1)
    
    # Canny edges
    lower_thresh = int(0.5 * otsu_value)
    upper_thresh = int(1.5 * otsu_value)
    edges = cv2.Canny(eroded, lower_thresh, upper_thresh)
    
    return {
        'gaussian': gaussian,
        'grayscale': cv2.cvtColor(greyscale, cv2.COLOR_GRAY2BGR),
        'otsu': cv2.cvtColor(otsu_thresh, cv2.COLOR_GRAY2BGR),
        'contours': contour_vis,
        'mask': cv2.cvtColor(masked_greyscale, cv2.COLOR_GRAY2BGR),
        'dilated': cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR),
        'eroded': cv2.cvtColor(eroded, cv2.COLOR_GRAY2BGR),
        'edges': cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    }


def process_frame_intermediate(frame, mode, foul_line_params=None):
    """
    Process frame for intermediate visualization.
    
    Parameters:
    -----------
    frame : numpy.ndarray
        Input frame
    mode : str
        Intermediate mode name
    foul_line_params : dict
        Foul line parameters (needed for vertical modes)
    
    Returns:
    --------
    numpy.ndarray : Processed frame
    """
    if 'horizontal' in mode:
        intermediates = get_horizontal_intermediates(frame)
        key = mode.replace('_horizontal', '')
        return intermediates.get(key, frame)
    
    elif mode == 'hough_lines_vertical':
        # Special handler for Hough lines visualization
        return get_vertical_hough_lines(frame, foul_line_params)
    
    elif 'vertical' in mode:
        intermediates = get_vertical_intermediates(frame, foul_line_params)
        key = mode.replace('_vertical', '')
        return intermediates.get(key, frame)
    
    return frame


def create_intermediate_video(video_path, output_path, mode, detect_foul_func):
    """
    Create a video showing intermediate processing step.
    
    Parameters:
    -----------
    video_path : str
        Input video path
    output_path : str
        Output video path
    mode : str
        Intermediate visualization mode
    detect_foul_func : function
        Function to detect foul line (needed for vertical modes)
    """
    print(f"  Creating intermediate video: {mode}")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"    Error: Could not open video")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup video writer - use mp4v codec (most reliable)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    final_output_path = os.path.splitext(output_path)[0] + '.mp4'
    out = cv2.VideoWriter(final_output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"    Error: Could not initialize video writer")
        cap.release()
        return
    
    frame_count = 0
    
    for _ in tqdm(range(total_frames), desc=f"    {mode}", leave=False):
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Get foul line params for vertical modes
        foul_line_params = None
        if 'vertical' in mode:
            _, _, foul_line_params = detect_foul_func(frame)
        
        # Process frame
        processed_frame = process_frame_intermediate(frame, mode, foul_line_params)
        
        out.write(processed_frame)
        frame_count += 1
    
    cap.release()
    out.release()
    
    print(f"    ✓ Saved: {os.path.basename(final_output_path)}")
