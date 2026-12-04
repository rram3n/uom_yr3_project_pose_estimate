import bpy
import numpy as np

# === 1. Extract Extrinsic Camera Matrix ===
# Select the camera object
camera = bpy.data.objects['Camera']

# Get the camera's world matrix and invert it for world-to-camera transformation
matrix_world = camera.matrix_world
extrinsic_matrix = np.linalg.inv(np.array(matrix_world))

print("Extrinsic Camera Matrix (World to Camera):\n", extrinsic_matrix)

# === 2. Compute Intrinsic Camera Matrix ===
# Retrieve camera data
cam_data = camera.data
focal_length_mm = cam_data.lens
sensor_width_mm = cam_data.sensor_width
sensor_height_mm = cam_data.sensor_height
resolution_x_px = bpy.context.scene.render.resolution_x
resolution_y_px = bpy.context.scene.render.resolution_y
sensor_fit = cam_data.sensor_fit

# Compute focal lengths in pixels
if sensor_fit == 'VERTICAL':
    fx = (focal_length_mm * resolution_y_px) / sensor_height_mm
    fy = fx
else:
    fx = (focal_length_mm * resolution_x_px) / sensor_width_mm
    fy = (focal_length_mm * resolution_y_px) / sensor_height_mm

cx = resolution_x_px / 2
cy = resolution_y_px / 2

intrinsic_matrix = np.array([
    [fx,  0,  cx],
    [0,  fy,  cy],
    [0,   0,   1]
])

print("\nIntrinsic Camera Matrix (K):\n", intrinsic_matrix)
