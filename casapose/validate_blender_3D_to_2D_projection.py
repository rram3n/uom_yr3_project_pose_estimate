import numpy as np
import cv2
import os

def project(xyz, K, RT):
    """
    xyz: [N, 3]
    K: [3, 3]
    RT: [3, 4]
    """
    RT = RT[:3, :]
    xyz = xyz[:, :3]
    xyz_proj = np.dot(xyz, RT[:, :3].T) + RT[:, 3:].T
    xyz = np.dot(xyz_proj, K.T)
    xy = xyz[:, :2] / xyz[:, 2:]
    return xy, xyz_proj

def project_with_transform(xyz, K, RT):
    """
    Project 3D points from Blender world coordinates to OpenCV image coordinates.
    
    This function follows these steps:
      1. Compute the camera coordinates in Blender’s convention:
         X_cam_blender = R_blender @ X_world + t_blender
      2. Convert the camera coordinates from Blender convention to OpenCV convention:
         X_cam_opencv = M @ X_cam_blender
         where M is defined such that:
           x_cv = - y_blender,
           y_cv = - z_blender,
           z_cv =   x_blender.
      3. Project the OpenCV camera coordinates using the intrinsic matrix K.
    
    Parameters:
      xyz: [N, 3] numpy array of 3D world points in Blender convention.
      K:   [3, 3] camera intrinsic matrix (OpenCV convention; positive fx, fy).
      RT:  [3, 4] camera extrinsic matrix in Blender convention.
    
    Returns:
      xy:            [N, 2] projected 2D points in image coordinates.
      X_cam_opencv:  [N, 3] 3D points in the camera coordinate system (OpenCV convention).
    """
    
    # Ensure xyz is [N,3]
    xyz = xyz[:, :3]
    # Use only the first 3 rows of RT (ignore any extra homogeneous row)
    RT = RT[:3, :]
    
    # Extract the rotation and translation from the Blender extrinsics.
    R_blender = RT[:, :3]
    t_blender = RT[:, 3]
    
    # 1. Transform world points into the camera coordinate frame (Blender convention)
    # For each point: X_cam_blender = R_blender * X_world + t_blender
    X_cam_blender = np.dot(xyz, R_blender.T) + t_blender.reshape(1, 3)
    
    # 2. Convert camera coordinates from Blender to OpenCV:
    # Blender camera:  x = in, y = left, z = up
    # OpenCV camera:    x = right, y = down, z = in
    # So we want:
    #   x_cv = - y_blender,
    #   y_cv = - z_blender,
    #   z_cv =   x_blender.
    M = np.array([
        [0, -1,  0],
        [0,  0, -1],
        [1,  0,  0]
    ])
    M = np.array([
        [-1, 0,  0],
        [0,  1, 0],
        [0,  0,  1]
    ])
    # Apply the conversion to each point:
    X_cam_opencv = (M @ X_cam_blender.T).T  # transpose back to [N,3]
    
    # 3. Project the OpenCV camera coordinates using the intrinsic matrix.
    # Multiply each camera coordinate by K and then perform perspective division.
    X_img = np.dot(X_cam_opencv, K.T)
    xy = X_img[:, :2] / X_img[:, 2:3]
    
    return xy, X_cam_opencv



def draw_circle_on_image(image_path, output_path, point_2d, radius=5, color=(0, 0, 255), thickness=-1):
    """
    Draw a circle on the image at the specified 2D point.
    
    Parameters:
      image_path: Path to the input image.
      output_path: Path to save the output image.
      point_2d: 2D coordinates of the point where the circle will be drawn.
      radius: Radius of the circle.
      color: Color of the circle in BGR format.
      thickness: Thickness of the circle outline. If -1, the circle will be filled.
    """
    # Load the image
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Unable to load image at {image_path}")
        return
    
    # Draw the circle
    cv2.circle(image, (int(point_2d[0]), int(point_2d[1])), radius, color, thickness)
    
    # Save the output image
    cv2.imwrite(output_path, image)
    print(f"Image saved to {output_path}")

def transform_axis_blender(coordinates):
    """
    (Optional) Transform coordinates using the same conversion matrix.
    
    This function converts from Blender to OpenCV coordinates using:
      x_cv = - y_blender, y_cv = - z_blender, z_cv = x_blender.
      
    Parameters:
      coordinates: [N, 3] or [4, 4] matrix containing coordinates or transformation matrix
      
    Returns:
      transformed_coordinates: Coordinates in the new axis system.
    """
    # Use the same conversion matrix as above.
    transform = np.array([
        [0, -1,  0],
        [0,  0, -1],
        [1,  0,  0]
    ])
    
    if coordinates.shape == (4, 4):
        transformed = np.eye(4)
        transformed[:3, :3] = transform @ coordinates[:3, :3]
        transformed[:3, 3] = transform @ coordinates[:3, 3]
        return transformed
    else:
        return coordinates @ transform.T

# === Camera Intrinsics (OpenCV convention: fx and fy are positive) ===
camera_matrix = np.array([
    [888.88888889, 0, 320.0],
    [0, 666.66666667, 240.0],
    [0, 0, 1]
])

# === Camera Pose in World Frame (in mm) ===
cam_pose_world = np.array([
    [-1.74497484e-02,  4.99660068e-01, -8.66045797e-01, -7.31410000],
    [-9.99695414e-01, -2.38381286e-02,  6.38935316e-03, -4.80430000],
    [-1.74524064e-02,  8.65893504e-01,  4.99923848e-01,  7.44240000],
    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
])

# === Invert Camera Matrix (World → Camera) (in mm) ===
E = np.array([
    [-1.74497484e-02, -9.99695414e-01, -1.74524064e-02, -4.80057809],
    [ 4.99660068e-01, -2.38381286e-02,  8.65893504e-01, -2.90428763],
    [-8.66045797e-01,  6.38935316e-03,  4.99923848e-01, -1.00242824e+01],
    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
])

# === Object Position in World Coordinates (mm) ===
true_world_matrix = np.array([
    [ 0.01, 0, 0,  3e+3   ],
    [ 0, 0.01, 0, -3.61e+3],
    [ 0, 0, 0.01,  1e+3   ],
    [ 0, 0, 0,  1   ]
])

true_world_coords = np.array([
    [[3, -3.61, 1]],
    [[3, -7.69, 1]],
    [[5.85613, -5.25512, 1]]
])

est_coords = np.array([
    [[226, 274]],
    [[524, 268]],
    [[340, 179]],
])

# Create output directory if it doesn't exist
output_dir = './2d_pose_est_img_flipped_fx'
os.makedirs(output_dir, exist_ok=True)

# Loop through images in the input directory
input_dir = './output/inference_test_blender_drill_8/images'
image_files = [f for f in os.listdir(input_dir) if f.endswith('.png') or f.endswith('.jpg')]

for i, filename in enumerate(image_files):
    if i < len(true_world_coords):
        image_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        arr = true_world_coords[i]

        # Project 3D points using the transformation from Blender to OpenCV
        point_2d, point_3d = project_with_transform(arr, camera_matrix, E)
        
        print("===" * 30)
        print("3D Position (world):", arr, '\n')
        print("2D Position (projected):", point_2d)
        print("2D Position (estimated):", est_coords[i])
        print("===" * 30)
        
        # Uncomment the next line to draw a circle on the image at the projected point.
        # draw_circle_on_image(image_path, output_path, point_2d[0])
