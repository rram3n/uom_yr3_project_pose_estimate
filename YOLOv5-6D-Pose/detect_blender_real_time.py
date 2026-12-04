import os
import time
import cv2
import yaml
import torch
import numpy as np
from pathlib import Path
from models.experimental import attempt_load
from utils.general import check_img_size, scale_coords, set_logging
from utils.datasets import LoadImages
from utils.torch_utils import select_device, time_synchronized
from utils.pose_utils import box_filter, get_camera_intrinsic, pnp, MeshPly
from scipy.spatial.transform import Rotation

# ───────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ───────────────────────────────────────────────────────────────────────────────
LIVE_IMG       = '../casapose/DATAPATH/lmo_blender_drill2/live_stream.jpg'
#LIVE_IMG       = './data/lmo_report_test/full_img_set/rgb/000000.png'
IMGSZ          = 640
DEVICE         = '0'  # GPU id or 'cpu'
CONF_THRES     = 0.25
WEIGHTS        = './weights/LINEMOD/driller/weights/best.pt'
MESH_PLY       = './data/LINEMOD_updated/driller/driller.ply'
DESIRED_OBJ    = 'obj_000008'
# ───────────────────────────────────────────────────────────────────────────────
#  FUNCTIONS
# ───────────────────────────────────────────────────────────────────────────────
def declare_objects():
    """Returns object list, dictionary, keypoints, and cuboids."""

    obj_list = [
        'obj_000001', 'obj_000005', 'obj_000006', 'obj_000008',
        'obj_000009', 'obj_000010', 'obj_000011', 'obj_000012'
    ]

    obj_dict = {
        "obj_000001": "ape",
        "obj_000005": "wateringcan",
        "obj_000006": "cat",
        "obj_000008": "drill",
        "obj_000009": "duck",
        "obj_000010": "eggbox",
        "obj_000011": "glue",
        "obj_000012": "holepuncher"
    }
    keypoints_array = np.array([[
                                #"obj_000001": "ape"
                                [[[-9.7732497e-03, 3.6659201e-03, -1.4534000e-03],
                                [3.6046398e+01, -1.4680500e+01, -4.5020599e+01],
                                [-3.0289101e+01, -7.2402501e+00, -4.2632900e+01],
                                [7.4425201e+00, 2.3966400e+01, -3.9362701e+01],
                                [-4.3485899e+00, 3.6769500e+00, 4.5835800e+01],
                                [6.2882501e-01, -3.6412800e+01, -2.7732599e+01],
                                [-2.6754901e-01, 3.7588799e+01, -4.7640200e+00],
                                [3.0029400e+01, -2.3939800e+01, -8.1097898e+00],
                                [-2.8789900e+01, -1.9449200e+01, -9.0417604e+00]]],

                                #"obj_000005": "wateringcan"
                                [[[1.6300200e-02, -2.3040799e-03, -1.1291500e-02],
                                [5.5248199e+00, 5.4157101e+01, -9.6322701e+01],
                                [-4.1018100e+00, 1.2732400e+01, 9.6678497e+01],
                                [-9.1580000e+00, -4.1244202e+01, -8.7472397e+01],
                                [7.3375401e+00, 9.0886101e+01, -1.1365300e+01],
                                [-1.0262200e+01, -9.0547600e+01, -3.7563899e-01],
                                [-4.7794201e+01, 1.6508699e+01, -5.6376900e+01],
                                [4.8287998e+01, 2.4022501e+00, -6.2877899e+01],
                                [4.6154099e+01, 1.1302400e+01, 4.9851101e+01]]],

                                # "obj_000006": "cat"
                                [[[1.7128000e-02, -4.5700101e-03, -5.3901700e-03],
                                [2.0947300e+01, -6.1587502e+01, -5.4198200e+01],
                                [-2.0933701e+01, 6.3563000e+01, 2.6130899e+01],
                                [2.8901501e+01, 2.7392700e+01, -5.7568199e+01],
                                [1.4403200e+00, -5.8665901e+01, 2.2473900e+01],
                                [1.2946500e+01, 1.4082400e+01, 5.8292999e+01],
                                [-2.8743299e+01, 1.6301001e+01, -5.2558300e+01],
                                [-3.3441200e+01, -4.1310501e+01, -5.4232101e+01],
                                [2.3869900e+01, 4.1699699e+01, 1.6587299e+01]]],

                                #"obj_000008": "drill"
                                [[[-2.4108901e-03, -6.2332200e-03, -6.3247699e-03],
                                [1.1291000e+02, -3.4727199e+00, 9.2172699e+01],
                                [-1.1182900e+02, 3.1709600e-02, 6.1154400e+01],
                                [-6.2377201e+01, 1.0970700e+01, -1.0025700e+02],
                                [4.2661201e+01, -2.4666700e+01, -9.9452499e+01],
                                [1.0724100e+01, -3.5357201e+00, 1.0133300e+02],
                                [-4.1970699e+01, -3.1155399e+01, 5.4645599e+01],
                                [4.9310899e+00, 3.6434399e+01, -9.7123596e+01],
                                [5.6840302e+01, -4.2665200e+00, 4.8058399e+01]]],

                                #"obj_000009": "duck"
                                [[[-3.4179699e-03, -9.8838797e-03, 3.9329501e-03],
                                [4.9320702e+01, 6.2302999e+00, -4.0302898e+01],
                                [-4.6246700e+01, 2.3396499e+00, -3.7502899e+01],
                                [1.2448000e+01, -3.3365299e+01, -4.0734501e+01],
                                [3.9640200e+00, 3.4297600e+01, -4.0923302e+01],
                                [4.5272598e+01, -1.0067500e+00, 2.1399401e+01],
                                [6.6833901e+00, -3.1548400e+00, 4.2783199e+01],
                                [-2.3509399e+01, -2.7834400e+01, -1.9335600e+01],
                                [-4.1355202e+01, 1.3988900e-01, 1.3391900e+00]]],

                                #"obj_000010": "eggbox"
                                [[[-1.7417900e-02, -4.2999300e-01, -1.3252300e-02],
                                [-7.0443398e+01, 4.3526299e+01, 4.2999201e+00],
                                [7.3233902e+01, 3.5586300e+01, 4.8644700e+00],
                                [6.7131897e+01, -4.4466202e+01, -2.7725799e+00],
                                [-7.0990898e+01, -3.6974701e+01, -1.3353300e+00],
                                [-4.7924999e+01, 5.5036702e+00, -3.2836399e+01],
                                [2.2584101e+01, 4.1242500e+01, 3.2724400e+01],
                                [-2.4753901e+01, -4.0470100e+01, 3.2213699e+01],
                                [4.7744598e+01, 4.2735401e-01, -3.1653799e+01]]],

                                #"obj_000011": "glue"
                                [[[9.9391900e-03, -1.1459400e-02, 6.8359398e-03],
                                [-9.1147299e+00, -3.1402399e+01, -8.5777802e+01],
                                [9.7676700e-01, 2.9348700e+00, 8.6390404e+01],
                                [6.4356799e+00, 3.7870701e+01, -6.3978802e+01],
                                [9.7071304e+00, -3.6640800e+01, -3.6885799e+01],
                                [-1.5302700e+01, 1.4431200e+00, -4.7971500e+01],
                                [-6.0784298e-01, -1.2160700e+01, 4.3689098e+01],
                                [1.7079800e+01, 1.9666600e+00, -8.3763802e+01],
                                [-4.1084499e+00, 3.5197800e+01, -2.3239799e+01]]],
                                
                                #"obj_000012": "holepuncher"
                                [[[-0.00317764, -0.00389862, 0.0116768],
                                [45.3747, 47.1416, -37.7327],
                                [-34.1938, -52.1613, -38.8932],
                                [-37.2968, 48.9418, -39.6015],
                                [39.7582, 48.9375, 35.2916],
                                [44.2335, -42.2343, -37.7516],
                                [39.6273, -44.8461, 35.1788],
                                [-15.6101, 52.0532, 11.4769],
                                [-50.3098, -12.8502, -5.48413]]]
                                
                                ]])

    cuboids_array = np.array([
                                #"obj_000001": "ape"
                                [[[-37.92094, -38.788555, -45.88129],
                                [-37.92094, -38.788555, 45.87838],
                                [-37.92094, 38.795883, -45.88129],
                                [-37.92094, 38.795883, 45.87838],
                                [37.901394, -38.788555, -45.88129],
                                [37.901394, -38.788555, 45.87838],
                                [37.901394, 38.795883, -45.88129],
                                [37.901394, 38.795883, 45.87838]]],

                                #"obj_000005": "wateringcan"
                                [[[-50.35713, -90.89071, -96.8516],
                                [-50.35713, -90.89071, 96.82902],
                                [-50.35713, 90.8861, -96.8516],
                                [-50.35713, 90.8861, 96.82902],
                                [50.38973, -90.89071, -96.8516],
                                [50.38973, -90.89071, 96.82902],
                                [50.38973, 90.8861, -96.8516],
                                [50.38973, 90.8861, 96.82902]]],

                                # "obj_000006": "cat"
                                [[[-33.44303, -63.791, -58.71809],
                                [-33.44303, -63.791, 58.707314],
                                [-33.44303, 63.781857, -58.71809],
                                [-33.44303, 63.781857, 58.707314],
                                [33.47729, -63.791, -58.71809],
                                [33.47729, -63.791, 58.707314],
                                [33.47729, 63.781857, -58.71809],
                                [33.47729, 63.781857, 58.707314]]],

                                #"obj_000008": "drill"
                                [[[-114.72308, -37.718895, -103.983604],
                                [-114.72308, -37.718895, 103.97095],
                                [-114.72308, 37.706425, -103.983604],
                                [-114.72308, 37.706425, 103.97095],
                                [114.71827, -37.718895, -103.983604],
                                [114.71827, -37.718895, 103.97095],
                                [114.71827, 37.706425, -103.983604],
                                [114.71827, 37.706425, 103.97095]]],

                                #"obj_000009": "duck"
                                [[[-52.200897, -38.71081, -42.8214],
                                [-52.200897, -38.71081, 42.82927],
                                [-52.200897, 38.691044, -42.8214],
                                [-52.200897, 38.691044, 42.82927],
                                [52.194057, -38.71081, -42.8214],
                                [52.194057, -38.71081, 42.82927],
                                [52.194057, 38.691044, -42.8214],
                                [52.194057, 38.691044, 42.82927]]],

                                #"obj_000010": "eggbox"
                                [[[-75.0917, -54.39756, -34.629425],
                                [-75.0917, -54.39756, 34.602924],
                                [-75.0917, 53.53758, -34.629425],
                                [-75.0917, 53.53758, 34.602924],
                                [75.05686, -54.39756, -34.629425],
                                [75.05686, -54.39756, 34.602924],
                                [75.05686, 53.53758, -34.629425],
                                [75.05686, 53.53758, 34.602924]]],

                                #"obj_000011": "glue"
                                [[[-18.320473, -38.923126, -86.376724],
                                [-18.320473, -38.923126, 86.3904],
                                [-18.320473, 38.900208, -86.376724],
                                [-18.320473, 38.900208, 86.3904],
                                [18.340351, -38.923126, -86.376724],
                                [18.340351, -38.923126, 86.3904],
                                [18.340351, 38.900208, -86.376724],
                                [18.340351, 38.900208, 86.3904]]],

                                #"obj_000012": "holepuncher"
                                [[[-50.4439, -54.2485, -45.4],
                                [-50.4439, -54.2485, 45.4],
                                [-50.4439, 54.2485, -45.4],
                                [-50.4439, 54.2485, 45.4],
                                [50.4440, -54.2485, -45.4],
                                [50.4440, -54.2485, 45.4],
                                [50.4440, 54.2485, -45.4],
                                [50.4440, 54.2485, 45.4]]]
                                
                                ])
    
    return obj_list, obj_dict, keypoints_array, cuboids_array

def draw_bb(
    xy,
    img,
    color_lines=(0, 0, 255),
    color_points=(0, 255, 255),
    width=2,
    line_type=cv2.LINE_4,
):
    xy = xy.astype(int)
    xy = tuple(map(tuple, xy))
    cv2.line(img, xy[0], xy[1], color_lines, width, line_type)
    cv2.line(img, xy[1], xy[3], color_lines, width, line_type)
    cv2.line(img, xy[3], xy[2], color_lines, width, line_type)
    cv2.line(img, xy[2], xy[0], color_lines, width, line_type)
    cv2.line(img, xy[0], xy[4], color_lines, width, line_type)
    cv2.line(img, xy[4], xy[5], color_lines, width, line_type)
    cv2.line(img, xy[5], xy[7], color_lines, width, line_type)
    cv2.line(img, xy[7], xy[6], color_lines, width, line_type)
    cv2.line(img, xy[6], xy[4], color_lines, width, line_type)
    cv2.line(img, xy[2], xy[6], color_lines, width, line_type)
    cv2.line(img, xy[7], xy[3], color_lines, width, line_type)
    cv2.line(img, xy[1], xy[5], color_lines, width, line_type)

    for p in xy:
        cv2.circle(img, p, 1, color_points, -1)
    return img

def draw_axes(img, keypoints, colors = [(255, 0, 0), (0, 255, 0),(0, 125, 255)], thickness = 2 ):

    # finds the center point
    center = np.mean(keypoints, axis=0)
    center = [int(i) for i in center]

    # X-axis (red) - pointing up
    top_points = keypoints[1:5]  # Get all top points
    top_center = np.mean(top_points, axis=0)
    top_coords = [int(top_center[0]), int(top_center[1])]

    # Y-axis (green) - pointing right
    right_points = np.array([keypoints[1], keypoints[3], keypoints[5], keypoints[7]])  # All right side points
    right_center = np.mean(right_points, axis=0)
    right_coords = [int(right_center[0]), int(right_center[1])]
    
    # Z-axis (blue) - pointing front
    front_points = np.array([keypoints[1], keypoints[2], keypoints[5], keypoints[6]])  # All front points
    front_center = np.mean(front_points, axis=0)
    front_coords = [int(front_center[0]), int(front_center[1])]
    
    # draws lines
    cv2.line(img, center, top_coords, colors[0], thickness)

    cv2.line(img, center, right_coords, colors[1], thickness)

    cv2.line(img, center, front_coords, colors[2], thickness)

    return img

# ───────────────────────────────────────────────────────────────────────────────
#  INITIALIZE
# ───────────────────────────────────────────────────────────────────────────────
set_logging()
device = select_device(DEVICE)
half   = device.type != 'cpu'

# ───────────────────────────────────────────────────────────────────────────────
#  LOAD MODEL
# ───────────────────────────────────────────────────────────────────────────────
print(f"\nLoading model {WEIGHTS} on device: {device}…")
model = attempt_load(WEIGHTS, map_location=device)  # load FP32 model
torch.save(model.state_dict(), "state_dict_model.pt")
stride = int(model.stride.max())  # model stride
imgsz = check_img_size(IMGSZ, s=stride)  # check img_size
if half:
    model.half()  # to FP16
# run inference
if device.type != 'cpu':
    model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once
print("Model loaded.\n")

# ───────────────────────────────────────────────────────────────────────────────
#  CAMERA & OBJECT VARIABLE SETUP
# ───────────────────────────────────────────────────────────────────────────────
# single static camera intrinsics (blender)
CAM_MAT = np.array([[888.89, 0, 320.0],
                    [0, 666.67, 240.0],
                    [0, 0, 1]], dtype=np.float32)

# prepare 3D cuboid
obj_list, obj_dict, keypoints_array, cuboids_array = declare_objects()
obj_idx           = obj_list.index(DESIRED_OBJ)
corners3D_full    = cuboids_array[obj_idx][0]   # (8×3)

# OpenCV window
cv2.namedWindow("Live Pose", cv2.WINDOW_NORMAL)
print("Starting live inference, press 'q' to quit.\n")

# ───────────────────────────────────────────────────────────────────────────────
#  LIVE LOOP
# ───────────────────────────────────────────────────────────────────────────────
while True:
    if not os.path.exists(LIVE_IMG):
        time.sleep(0.2)
        continue

    im0 = cv2.imread(LIVE_IMG)  # BGR
    if im0 is None:
        time.sleep(0.2)
        continue

    # 1) Preprocess: BGR → RGB → tensor → CHW 
    img = cv2.cvtColor(im0, cv2.COLOR_BGR2RGB) # BGR to RGB
    img = torch.from_numpy(img).to(device) # to tensor
    img = img.permute(2, 0, 1) # HWC to CHW where H = height, W = width, C = channels (3 since RGB)
    img = img.half() if half else img.float()  # uint8 to fp16/32
    img /= 255.0  # 0 - 255 to 0.0 - 1.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # 2) Inference
    pred, _ = model(img, augment=False)
    pred = box_filter(pred, conf_thres=CONF_THRES)

    # 3) If a loop through the detections:
    if len(pred):
        for i, det in enumerate(pred):
            # detection loop where poses are calculated
            if len(det):
                det = det.cpu()
                # Rescale boxes from img_size to im0 size
                scale_coords(img.shape[2:], det[:, :18], (480, 640), ((1.0, 1.0), (0.0, 0.0)))  # native-space pred
                #### original code:scale_coords(img.shape[2:], det[:, :18], shapes[0], shapes[1]) ####

                prediction_confidence = det[i, 18]

                box_predn = det[0, :18].clone().cpu()
                # Denormalize the corner predictions 
                corners2D_pr = np.array(np.reshape(box_predn, [9, 2]), dtype='float32')

                # 4) Solve PnP
                R_pr, t_pr = pnp(np.array(np.transpose(np.concatenate((np.zeros((3, 1)), cuboids_array[obj_idx][0].T), axis=1)), dtype='float32'), corners2D_pr, np.array(CAM_MAT, dtype='float32'))

                # 5) Draw Bounding Box
                corn2D_pr= corners2D_pr[1:, :] # Remove the first point (center) for drawing

                im0 = draw_bb(
                                        corn2D_pr,  # Estimated corners
                                        im0,
                                        color_lines=(255, 255, 255),  # white color for estimated
                                        color_points=(0, 0, 255),  # blue points
                                        width=2,  # Thinner lines for estimated truth
                                        line_type=cv2.LINE_AA  # Anti-aliased line
                                    )
                # 6) Draw Axes
                im0 = draw_axes(im0, corners2D_pr, colors=[(255, 0, 0), (0, 255, 0), (0, 125, 255)], thickness=2)

                # 7) Draw estimated center
                est_center  = np.mean(corn2D_pr, axis=0).astype(int)
                cv2.circle(im0, 
                (int(est_center[0]), int(est_center[1])), 
                radius=5,           # Larger radius for visibility
                color=(255, 255, 0),  # Orange
                thickness=-1)       # Filled circle

    else:
        print("No detection found.")

    # 8) Display
    cv2.imshow("Live Pose", im0)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
