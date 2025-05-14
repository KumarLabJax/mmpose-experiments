"""
This script is used to create a schematic of the PCK (Percentage of Correct Keypoints) metric.
It is used to visualize the PCK metric for a given keypoint and a given threshold.
This is not directly used in the ground-truth pipeline, but is useful for understanding the PCK metric and will be a panel in the paper.
The script is hard-coded since it is just an example.
"""
import cv2
import numpy as np

# Load image
img = cv2.imread("/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_example_image.png") 
img_display = img.copy()

# Define keypoints (x, y) – update based on your annotations
nose = (351, 280)
tail_base = (197, 219)

# Compute body length
body_length = np.linalg.norm(np.array(nose) - np.array(tail_base))

# Define thresholds (as percentages of body length)
thresholds = [0.1, 0.2, 0.5]
set1_green_bgr = (74, 175, 77)
set1_blue_bgr = (184, 126, 55)
set1_red_bgr = (28, 26, 228)
colors = [set1_green_bgr, set1_blue_bgr, set1_red_bgr]

# Draw keypoints
nose_color_bgr = (255, 0, 255)  # Magenta
tail_color_bgr = (255, 255, 0)  # Cyan
cv2.circle(img_display, nose, 4, nose_color_bgr, -1)
cv2.circle(img_display, tail_base, 4, tail_color_bgr, -1)

# Draw PCK circles around nose
for t, color in zip(thresholds, colors):
    radius = int(body_length * t)
    cv2.circle(img_display, nose, radius, color, 2)

# Add legend text using OpenCV's fonts
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.7
font_thickness = 2

legend_info = [
    {"text": "Magenta = Nose", "pos": (10, 20), "color": nose_color_bgr},
    {"text": "Cyan = Tail Base", "pos": (10, 40), "color": tail_color_bgr},
    {"text": "10% body length", "pos": (10, 60), "color": colors[0]},
    {"text": "20% body length", "pos": (10, 80), "color": colors[1]},
    {"text": "50% body length", "pos": (10, 100), "color": colors[2]}
]

for item in legend_info:
    cv2.putText(img_display, item["text"], item["pos"], font, font_scale, item["color"], font_thickness)

# Save
cv2.imwrite("/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_visualization.png", img_display)
