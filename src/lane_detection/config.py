"""
Configuration file for bowling lane detection - Phase 1
Edit parameters here without touching the main code

Version: 1.0.0
Authors: Mohammad Umayr Romshoo, Mohammad Ammar Mughees
Last Updated: January 30, 2026
"""

import os

# ============================================
# PROJECT PATHS
# ============================================

# Base paths (relative to project root)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ASSETS_DIR = os.path.join(PROJECT_ROOT, 'assets', 'input')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

# List of videos to process (will be loaded from assets/input/)
VIDEO_FILES = [
    'cropped_test3.mp4',
    'cropped_test6.mp4',
    'cropped_test7.mp4',
    'cropped_test9.mp4',
    'cropped_test10.mp4',
    'cropped_test12.mp4',
    'cropped_test13.mp4',
    'cropped_test14.mp4',
    'cropped_test15.mp4',
    'cropped_test16.mp4',
    'cropped_test18.mp4',
    'cropped_test19.mp4',
    'cropped_test20.mp4',
    'cropped_test21.mp4',
    'cropped_test22.mp4',
    'cropped_test23.mp4',
    'cropped_test24.mp4',
    'cropped_test25.mp4',
    'cropped_test26.mp4',
    'cropped_test27.mp4',
    'cropped_test28.mp4',
    'cropped_test29.mp4',
    'cropped_test30.mp4',
]

# Output configuration
SAVE_MASKED_VIDEO = True # Save masked video (will be deleted after processing if False)
SAVE_PREPROCESSED_VIDEO = True  # Save preprocessed video (will be deleted after processing if False)
SAVE_SOBEL_VIDEO = True # Save Sobel filter visualization video
SAVE_TOP_MASKED_VIDEO = False  # Save top boundary masked video
SAVE_COLLECTION_VIDEO = False  # Save collection video for all frames
SAVE_INTERMEDIATE_VIDEOS = True  # Enable legacy intermediate video debug system (see INTERMEDIATE_MODES below)

# Frame caching for faster iteration (saves ~4 mins per video during development)
SAVE_PREPROCESSED_FRAMES = True  # Save preprocessed frames as .npz file for reuse in later phases
SAVE_MASKED_FRAMES = True  # Save masked frames as .npz file for reuse in later phases
# When True: frames are saved to output/video_name/preprocessed_frames.npz (or masked_frames.npz)
# On next run: if file exists, loads from cache instead of reprocessing (huge speedup!)
# When False: always reprocess frames, don't save cache


# ============================================
# PHASE 1: DETECTION PARAMETERS
# ============================================

# --- Bottom & Side Boundaries (Foul Line & Master Lines) ---

# Number of frames to collect lines from (first N frames)
NUM_COLLECTION_FRAMES = 100

# Bin width for voting system (pixels)
BIN_WIDTH = 10

# Vote threshold (lines in bin must be > threshold * max_votes to be valid)
VOTE_THRESHOLD = 0.15  # 15%

# Angle tolerance for filtering lines (degrees)
ANGLE_TOLERANCE = 3

# Angle mode: 'from_vertical' or 'from_horizontal'
USE_ABSOLUTE_ANGLES = True  # True = from_vertical (recommended)
ANGLE_OFFSET = 0  # degrees

# Master line vertical search region (for midline crossing rejection)
# Defines the Y-range where lines are checked for crossing the vertical midline
# Useful for low camera angles where you want to focus on a specific vertical region
MASTER_LINE_VERTICAL_CROP_MODE = 'pixels_from_foul'  # Options: 'quarters', 'pixels_from_center', 'pixels_from_bottom', 'pixels_from_foul', 'fraction_from_bottom'
MASTER_LINE_Y_TOP_CROP = 0.25      # Top crop: 0.25 = 25% from top (used in 'quarters' mode)
MASTER_LINE_Y_BOTTOM_CROP = 0.75   # Bottom crop: 0.75 = 75% from top (used in 'quarters' mode)
MASTER_LINE_PIXELS_FROM_CENTER = 150  # Pixels above/below center (used in 'pixels_from_center' mode)
MASTER_LINE_PIXELS_FROM_BOTTOM = 300  # Pixels from bottom (used in 'pixels_from_bottom' mode)
MASTER_LINE_PIXELS_ABOVE_FOUL = 150  # Pixels above foul line (used in 'pixels_from_foul' mode)
MASTER_LINE_PIXELS_BELOW_FOUL = 100   # Pixels below foul line (used in 'pixels_from_foul' mode)
# Examples:
#   'quarters' mode: y_top = height * 0.25, y_bottom = height * 0.75 (default: wide range)
#   'pixels_from_center' mode: y_center ± pixels_from_center (e.g., center ± 150px for low angles)
#   'pixels_from_bottom' mode: y_bottom = height - pixels, y_top = y_bottom - 2*pixels (focused on bottom)
#   'pixels_from_foul' mode: y_top = foul_y - pixels_above, y_bottom = foul_y + pixels_below (BEST for low angles!)
#   'fraction_from_bottom' mode: Uses Y_BOTTOM_CROP as fraction from bottom


# --- Top Boundary (Pin Area) ---

# Frame Selection for Top Boundary Detection
# This allows detecting top boundary from only specific frames (faster processing)
# The detected line is then applied to ALL frames for visualization

# Frame selection mode:
#   'all'     - Process all frames (default, most accurate)
#   'last'    - Process only last N frames (useful when pins are clearest at end)
#   'first'   - Process only first N frames  
#   'range'   - Process specific frame range (start to end)
TOP_DETECTION_FRAME_MODE = 'last'

# Number of frames to use when mode is 'last' or 'first'
TOP_DETECTION_N_FRAMES = 20

# Frame range when mode is 'range' (inclusive)
TOP_DETECTION_FRAME_START = 200  # Start frame index (0-based)
TOP_DETECTION_FRAME_END = 250    # End frame index (inclusive)

# === HSV Masking for Brown Lane Detection ===
HSV_BROWN_LOWER = (0, 0, 50)      # Lower HSV threshold for brown color
HSV_BROWN_UPPER = (20, 255, 255)  # Upper HSV threshold for brown color

# === Gap Filling Parameters ===
# Fill small black patches (gaps in the masked lane)
GAP_FILL_MAX_PATCH_SIZE_ROW = 100  # Fill horizontal gaps ≤ 100px
GAP_FILL_MAX_PATCH_SIZE_COL = 50   # Fill vertical gaps ≤ 50px

# === Legacy Preprocessing Parameters ===
# Used by preprocess_frames.py for backward compatibility
TOP_REGION_RATIO = 0.3       # Top 30% of frame for patch removal during preprocessing
MAX_TOP_PATCH_AREA = 2000    # Maximum patch area to remove in top region during preprocessing

# === Small Patch Removal (Top Region Only) ===
# Remove small colored patches from top region (scoreboard, text, artifacts)
PATCH_REMOVAL_TOP_START_RATIO = 0.10    # Start cleaning at 10% from top
PATCH_REMOVAL_TOP_END_RATIO = 0.35      # End cleaning at 35% from top
PATCH_REMOVAL_MIN_AREA = 500            # Remove patches smaller than this (px²)
PATCH_REMOVAL_MAX_ASPECT_RATIO = 5.0   # Remove text-like elongated patches
PATCH_REMOVAL_BORDER_THICKNESS = 5      # Pixels around patch for context check

# === Sobel Edge Detection Parameters ===
SOBEL_KERNEL_SIZE = 3           # Sobel kernel size (1, 3, 5, 7)
SOBEL_EDGE_THRESHOLD = 10       # Minimum gradient strength for boundary points
SOBEL_STRONG_EDGE_THRESHOLD = 15  # Threshold for strong edge detection in rows

# === Boundary Search Region ===
TOP_SEARCH_START_RATIO = 0.10   # Start searching at 10% from top
TOP_SEARCH_END_RATIO = 0.35     # End searching at 35% from top
TOP_SEARCH_LEFT_MARGIN = 0      # Left margin (0 = full width)
TOP_SEARCH_RIGHT_MARGIN = None  # Right margin (None = full width)
TOP_SEARCH_SAMPLE_INTERVAL = 3  # Sample every N pixels horizontally

# === Line Fitting Parameters ===
TOP_LINE_VERTICAL_TOLERANCE = 5     # Look ±N pixels vertically for edges
TOP_LINE_MIN_EDGE_PIXELS = 10       # Minimum edge pixels per candidate row
TOP_LINE_TOP_CANDIDATES = 10        # Number of top candidate rows to consider

# === Angle Constraints ===
TOP_LINE_ANGLE_MIN = -3.0       # Minimum allowed angle (degrees)
TOP_LINE_ANGLE_MAX = 3.0        # Maximum allowed angle (degrees)

# === Outlier Removal ===
TOP_LINE_OUTLIER_IQR_MULTIPLIER = 1.5  # IQR multiplier for outlier detection
TOP_LINE_MIN_POINTS = 5         # Minimum points required for line fitting

# === Per-Frame Visualization Flags ===
# WARNING: Enabling these creates plots for EVERY frame and significantly slows processing!
# When enabled, all visualizations are saved to: output/<video_name>/intermediate/
# 
# Performance Impact:
#   - Per-frame plots can add 15-20 minutes to processing time for 250 frames
#   - Recommended: Keep ALL flags False for production use
#   - Enable only for debugging specific detection issues
#
# Master control (recommended - overrides individual flags below):
ENABLE_PER_FRAME_VISUALIZATIONS = False  # Set to True to enable all per-frame plots

# Individual visualization controls (only used if ENABLE_PER_FRAME_VISUALIZATIONS = True):
TOP_SAVE_HSV_MASK_VIZ = False           # Stage 1: HSV brown mask application
TOP_SAVE_GAP_FILL_VIZ = False           # Stage 2: Small gap filling
TOP_SAVE_PATCH_REMOVAL_VIZ = False      # Stage 3: Artifact removal from top region
TOP_SAVE_SOBEL_VIZ = False              # Stage 4: Sobel edge detection map
TOP_SAVE_BOUNDARY_POINTS_VIZ = False    # Stage 5: Sampled boundary points
TOP_SAVE_FITTED_LINE_VIZ = False        # Stage 6: Final fitted line
TOP_SAVE_COMPLETE_PIPELINE_VIZ = False  # Complete 6-panel pipeline view
TOP_SAVE_ZOOMED_REGION_VIZ = False      # Zoomed view of top detection region


# ============================================
# OUTPUT FOLDER STRUCTURE
# ============================================
# 
# output/<video_name>/
# ├── boundary_data.json              # Final boundary coordinates
# ├── preprocessed_frames.npz         # Cached preprocessed frames
# ├── masked_<video>.mp4              # Lane-masked video
# ├── preprocessed_<video>.mp4        # Preprocessed video
# ├── final_all_boundaries_<video>.mp4  # Final result with all 4 boundaries
# ├── top_vis_sobel_<video>.mp4       # Sobel visualization video
# ├── msac_fitting_<video>.png        # MSAC line fitting analysis
# ├── tracking_<video>.png            # Master line tracking plot
# ├── bin_analysis_left.png           # Left master line voting
# ├── bin_analysis_right.png          # Right master line voting
# └── intermediate/                   # Per-frame debug visualizations
#     ├── <video>_frame0000_hsv_mask.png         # (if enabled)
#     ├── <video>_frame0000_gap_filling.png      # (if enabled)
#     ├── <video>_frame0000_patch_removal.png    # (if enabled)
#     ├── <video>_frame0000_sobel_edges.png      # (if enabled)
#     ├── <video>_frame0000_boundary_points.png  # (if enabled)
#     ├── <video>_frame0000_fitted_line.png      # (if enabled)
#     ├── <video>_frame0000_top_detection_pipeline.png  # (if enabled)
#     └── ... (one set per frame if ENABLE_PER_FRAME_VISUALIZATIONS = True)


# ============================================
# FILE MANAGEMENT - WHAT TO SAVE/DELETE
# ============================================

# --- Analysis Plots (Always generated, one per video) ---

# Bin analysis plots (voting distribution)
SAVE_BIN_ANALYSIS_PLOTS = True

# Tracking analysis plots (stability over time)
SAVE_TRACKING_PLOTS = True

# MSAC fitting analysis plots (inliers/outliers/residuals)
SAVE_MSAC_PLOTS = True

# Top line intersection plots (Y coordinates)
SAVE_INTERSECTION_PLOTS = True

# Summary comparison plot (all videos)
SAVE_SUMMARY_PLOT = True


# --- Final Outputs (Always Saved) ---

# Final video with all 4 boundaries (ALWAYS SAVED)
# Located at: output/<video_name>/final_all_boundaries_<video_name>.mp4

# Boundary data JSON (ALWAYS SAVED)
# Located at: output/<video_name>/boundary_data.json

# Master line video with bottom/left/right (ALWAYS SAVED)
# Located at: output/<video_name>/master_final_<video_name>.mp4


# ============================================
# VISUALIZATION OPTIONS
# ============================================

# Main visualization mode for master line video
# Options: 'final', 'master_lines_only', 'with_stats'
VISUALIZATION_MODE = 'final'

# Intermediate folder for temporary files
INTERMEDIATE_FOLDER = 'intermediate'  # Subfolder name in output directory

# Legacy intermediate visualization system (for debugging bottom/side detection)
# Set to True to generate intermediate videos for debugging
# Available modes: 'edges_horizontal', 'edges_vertical', 'gaussian_vertical', 
#                  'grayscale_vertical', 'otsu_vertical', 'mask_vertical', etc.
INTERMEDIATE_MODES = [
    'edges_horizontal',
    'edges_vertical',
    'gaussian_vertical',
    'grayscale_vertical',
    'otsu_vertical',
    'mask_vertical',
    'hough_lines_vertical',  # Shows detected Hough lines (left=green, right=blue)
]

# ============================================
# DEBUG OPTIONS
# ============================================

# Print detailed debug information
DEBUG_MODE = False

# Save intermediate frames for debugging
SAVE_DEBUG_FRAMES = False
DEBUG_FRAME_INTERVAL = 10  # Save every Nth frame
