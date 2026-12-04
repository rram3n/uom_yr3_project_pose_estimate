import os
import time
import cv2
import numpy as np
import tensorflow as tf

# reuse your declare_objects() from test_inference_lmo_report.py
from test_inference_lmo_report import declare_objects

from casapose.utils.geometry_utils import project
from casapose.utils.draw_utils import draw_bb, draw_axes
from casapose.pose_estimation.pose_evaluation import poses_pnp
from casapose.pose_estimation.voting_layers_2d import CoordLSVotingWeighted
from casapose.pose_models.tfkeras import Classifiers

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
LIVE_IMG    = r".\DATAPATH\lmo_blender_drill2\live_stream.jpg"
MODEL_PATH  = "./data/pretrained_models/result_w_8.h5"
CAMERA      = "blender_cam"      # 'webcam' | 'dataset_cam' | 'blender_cam'
DESIRED_OBJ = "obj_000008"       # the key in your obj_list

# camera intrinsics (match Blender settings)
CAM_MATRICES = {
    "webcam":      np.array([[[567.48, 0,    355.38],
                              [0,     566.32,246.74],
                              [0,     0,     1     ]]]),
    "dataset_cam": np.array([[[572.41, 0,    325.26],
                              [0,     573.57,242.05],
                              [0,     0,     1     ]]]),
    "blender_cam": np.array([[[888.89, 0,    320.0 ],
                              [0,     666.67,240.0 ],
                              [0,     0,     1     ]]])
}
CAMERA_MATRIX = CAM_MATRICES[CAMERA]

# -----------------------------------------------------------------------------
# INITIALIZE OBJECT DATA & MODEL
# -----------------------------------------------------------------------------
print("Initializing object data...")
obj_list, obj_dict, keypoints_array, cuboids_array = declare_objects()
obj_idx = obj_list.index(DESIRED_OBJ)
print(f"\nDesired object is: '{DESIRED_OBJ}' at index {obj_idx}\n")

# convert to tensors
keypoints = tf.convert_to_tensor(keypoints_array, dtype=tf.float16)
cuboids   = tf.convert_to_tensor(cuboids_array, dtype=tf.float16)

no_objects = len(obj_list)
no_points  = keypoints_array.shape[-2]  # should be 9

print("\nBuilding and loading the CASAPose model...\n")

CASAPose = Classifiers.get("casapose_c_gcu5")
ver_dim  = no_points * 3  # dirs + confidence
net = CASAPose(
    ver_dim=ver_dim,
    seg_dim=1 + no_objects,
    input_shape=(480, 640, 3),
    weights="imagenet",
    base_model="resnet18"
)
net.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
for layer in net.layers:
    layer.trainable = False

print("\nModel loaded from", MODEL_PATH,'\n')

@tf.function
def infer_step(img_tensor):
    out = net(img_tensor, training=False)
    seg, dirs, conf = tf.split(out, [no_objects+1, no_points*2, -1], 3)
    coordLSV_in = [seg, dirs, conf]
    coords = CoordLSVotingWeighted(
        name="coords_ls_voting",
        num_classes=no_objects+1,
        num_points=no_points,
        filter_estimates=True
    )(coordLSV_in)
    poses = poses_pnp(coords, seg, keypoints, CAMERA_MATRIX, no_objects, min_num=200)
    return poses

# -----------------------------------------------------------------------------
# MAIN LOOP: READ → INFER → DRAW → DISPLAY
# -----------------------------------------------------------------------------
print("\nStarting live inference. Press 'q' to quit.\n")
cv2.namedWindow("Live Pose Estimation", cv2.WINDOW_NORMAL)

while True:
    if not os.path.exists(LIVE_IMG):
        # no file yet, wait
        time.sleep(0.2)
        continue

    #print("\nReading image:", LIVE_IMG)
    bgr = cv2.imread(LIVE_IMG)
    if bgr is None:
        print("\nFailed to read image, retrying...")
        time.sleep(0.2)
        continue

    #print("\nImage shape:", bgr.shape)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = [tf.expand_dims(rgb, 0)]

    #print("\nRunning inference...\n")
    poses_est = infer_step(inp)
    #print("\nInference completed.\n")

    RT = poses_est[0, obj_idx, 0].numpy()
    cuboid = cuboids_array[obj_idx][0]
    pts2d, _ = project(cuboid, CAMERA_MATRIX[0], RT)
    pts2d = pts2d.reshape((8,2)).astype(int)

    out = bgr.copy()
    draw_bb(pts2d, out, (0,255,0))
    draw_axes(out, pts2d)

    cv2.imshow("Live Pose Estimation", out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exit requested, shutting down.")
        break

cv2.destroyAllWindows()
