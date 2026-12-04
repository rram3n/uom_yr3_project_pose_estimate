from __future__ import print_function
import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tqdm import tqdm

from casapose.utils.geometry_utils import apply_offsets, project
from casapose.utils.draw_utils import draw_bb, draw_axes
from casapose.data_handler.image_only_dataset import ImageOnlyDataset
from casapose.pose_estimation.pose_evaluation import poses_pnp
from casapose.pose_estimation.voting_layers_2d import CoordLSVotingWeighted
from casapose.pose_models.tfkeras import Classifiers


def main():
    """Main function to run the inference pipeline."""
    # Define paths
    MODEL_PATH = "./data/pretrained_models/result_w_8.h5"
    MODEL_NAME = "result_w_8.h5"
    IMAGE_PATH = "./DATAPATH/lmo_blender_drill2/test_data"
    OUTPUT_BASE_PATH = "./output/inference_test_blender_drill"
    #os.makedirs(OUTPUT_PATH, exist_ok=True)
    camera = 'blender_cam' # 'webcam', 'dataset_cam', 'blender_cam'

    # Make incremental output path
    run_id = 0
    OUTPUT_PATH = f"{OUTPUT_BASE_PATH}_{run_id}"
    while os.path.exists(OUTPUT_PATH):
        if not os.listdir(OUTPUT_PATH):  # If folder is empty, reuse it
            abs_output_path = os.path.abspath(OUTPUT_PATH)
            print(f"Reusing existing empty folder: {OUTPUT_PATH}")
            print("output path = ", abs_output_path)
            break
        run_id += 1
        OUTPUT_PATH = f"{OUTPUT_BASE_PATH}_{run_id}"

    # Create the folder only if it does not exist
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
        abs_output_path = os.path.abspath(OUTPUT_PATH)
        print("output path = ", abs_output_path)

    # Temporary folder to output images and model checkpoints, it will add a train_ in front of the name
    CHECKPOINT_PATH = OUTPUT_PATH + "tmp/training_checkpoints" 

    # Data configuration
    height, width = 480, 640  # Image dimensions

    if camera == 'webcam':
        camera_matrix = np.array([
            [[567.4848, 0, 355.3875],
            [0, 566.3179, 246.73947],
            [0, 0, 1]]])
    elif camera == 'dataset_cam':
        camera_matrix = np.array([
            [[572.4114, 0., 325.2611],
            [0., 573.57043, 242.049],
            [0., 0., 1.]]])
    elif camera == 'blender_cam':
        '''
        camera_matrix = np.array([
            [[2666.6666666666665, 0, 960.0],
            [0, 2250.0, 540.0],
            [0, 0, 1]]])
        '''
        camera_matrix = np.array([
            [[888.88888889, 0, 320.0],
            [0, 666.66666667, 240.0],
            [0, 0, 1]]])
        
        
    # Obtain object list, dictionary, keypoint array and cuboid array from function
    print("Initializing object data...\n")
    obj_list, obj_dict, keypoints_array, cuboids_array = declare_objects()


    keypoints = tf.convert_to_tensor(keypoints_array, dtype=tf.float16)
    cuboids = tf.convert_to_tensor(cuboids_array, dtype=tf.float16)

    # print("keypoints: ", keypoints, "\n")
    # print("cuboids: ", cuboids, "\n")

    no_objects = len(obj_list) # 8
    print("number of objects: ",no_objects,"\n")

    no_points = 9
    #print(no_points)

    test_dataset = ImageOnlyDataset(root=IMAGE_PATH)
    #print(len(test_dataset))

    print("Object initilized!\n")


    print("Processing images...\n")
    testingdata, test_batches = process_images(IMAGE_PATH)
    testingdata_iterator = iter(testingdata)
    print("Image successfully processed!\n")


    print("Loading model...\n")
    net = load_model(MODEL_PATH, MODEL_NAME, CHECKPOINT_PATH, height, width, no_objects, no_points)
    print("Model successfully loaded!\n")


    print("Running inference... \n")
    test_batches = int(test_batches)

    loader_iterator, img_batches, est_poses, coords_list = runnetwork(net, testingdata_iterator, test_batches, camera_matrix, keypoints, no_objects+1, no_points, OUTPUT_PATH)

    #print("Estimated poses: ", est_poses)

    print("Inference completed! \n")

    print("Drawing bounding boxes...")

    image_output_path = os.path.join(OUTPUT_PATH, "images")  # Corrected path assignment
    
    cam_mat = camera_matrix[0]

    testingdata_iterator = iter(testingdata)

    # loops trhough all testing data --> 51 images
    for n, img_name in tqdm(enumerate(test_dataset.imgs), total=len(test_dataset.imgs)):
        img_batch = testingdata_iterator.get_next()
        ### IMAGEONLY
        img_batch = tf.expand_dims(img_batch, 0)
        img_batch = tuple(img_batch)

        img = img_batch[0][0]

        # EST POSE
        gt_poses = None
        poses_est = est_poses[n] # shape is (1, 8, 1, 3, 4) which represents (batch size, no of detected objects, instances of an object?, rotation matrix, transformation matrix)

        #print("Estimated poses shape: ", poses_est.shape, "\n")

        poses_est = np.reshape(poses_est, (1, 8, 3, 4))
        estimated_poses=poses_est[0] # shapes to (8, 3, 4)

        #print("estimated poses: ",estimated_poses, "\n")

        #print(img_name)

        file_prefix = img_name.split('/')[-1].split('.')[0]

        # Applies bounding boxes and saves images
        draw_bb_inference(
            gt_poses,
            obj_dict,
            obj_list,
            n,
            img = img, 
            estimated_poses=estimated_poses,
            cuboids=cuboids,
            camera_matrix=cam_mat,
            path=image_output_path,
            file_prefix=file_prefix,
            gt_pose=gt_poses
        )
        print("BB successfully drawn for image", n, " !\n")

    print("Inference complete!")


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

def load_model(model_path, model_name, checkpoint_path, height, width, no_objects, no_points):
    """Loads the CASAPose model with pretrained weights."""
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found in path: {model_path}")
    else:
        abs_model_path = os.path.abspath(model_path)
        print("Model path found: ", abs_model_path)


    #CASAPose = Classifiers.get("casapose_cond_weighted") # casapose_cond_weighted from original test code
    CASAPose = Classifiers.get("casapose_c_gcu5") # casapose_c_gcu5 from Berkeley code
    ver_dim = no_points * 2
    ver_dim += no_points # from estimate_confidence = True
        

    net = CASAPose(
        ver_dim=ver_dim,
        seg_dim=1 + no_objects,
        input_shape=(height, width, 3),
        input_segmentation_shape=None,
        weights="imagenet",
        base_model="resnet18"
    )

    checkpoint_prefix = os.path.join(checkpoint_path, "ckpt")
    checkpoint = tf.train.Checkpoint(network=net)  # , optimizer=optimizer)

    checkpoint = tf.train.Checkpoint(network=net)
    """ 
    net_path = "./tmp/frozen_model/data/pretrained_models/result_w_8.h5"
    print(net_path)
    net.load_weights(net_path, by_name=True, skip_mismatch=True)
    """
    net.load_weights(model_path, by_name=True, skip_mismatch=True)

    for layer in net.layers:
        layer.trainable = False

    #net.summary()

    return net

def process_images(image_path):
    """Loads and processes images from the dataset."""
    test_dataset = ImageOnlyDataset(root=image_path)
    testingdata, test_batches = test_dataset.generate_dataset(1)
    return testingdata, test_batches

def runnetwork(net, loader_iterator, batches, camera_matrix, keypoints, no_objects, no_points, output_path):
    """Runs the inference on the dataset using the trained model."""

    @tf.function
    def test_step(img_batch):
        start_time = tf.timestamp()
        net_input = [tf.expand_dims(img_batch[0][0], 0)]
        print(f"Net_input {net_input}")
        print(f"Net_input shape {net_input[0].shape}")
        output_net = net(net_input, training=False)  # all stages are present here
        output_seg, output_dirs, confidence = tf.split(output_net, [no_objects, no_points * 2, -1], 3)

        coordLSV_in = [output_seg, output_dirs, confidence]
        print(f"Number of objects: {no_objects}, Number of points: {no_points}")
        coords = CoordLSVotingWeighted(
            name="coords_ls_voting",
            num_classes=no_objects,
            num_points=no_points,
            filter_estimates=True,
        )(coordLSV_in)
        print(f"\n\n\ncamera matrix shape: {camera_matrix.shape}\n")
        poses_est = poses_pnp(
            coords, output_seg, keypoints, camera_matrix, no_objects-1, min_num=200
        )
        end_time = tf.timestamp()
        time_needed = end_time - start_time
        return time_needed, poses_est, coords
    
    speed = []
    img_batches = []
    est_poses = []
    coords_list = []
    
    # Runs inference batch-by-batch
    for batch_idx in tqdm(range(batches)):
        img_batch = loader_iterator.get_next()
        ### IMAGEONLY
        img_batch = tf.expand_dims(img_batch, 0)
        img_batch = tuple(img_batch)
        
        # Estimates 6D poses for each object
        time_needed, poses_est, coords = test_step(img_batch)

        """ 
        # Tracks inference speed.
        speed.append(time_needed)
        with open(output_path + "/speed_eval.csv", "a") as file:
            s = "{},{:.7f}\n".format(batch_idx + 1, time_needed)
            file.write(s)
        """
        img_batches.append(img_batch)
        est_poses.append(poses_est)
        coords_list.append(coords)

    #tf.print("Average speed: {}".format(tf.reduce_mean(speed[10:])), summarize=-1)

    return loader_iterator, img_batches, est_poses, coords_list

def project_relative(xyz, K, RT):
    """
    Project points relative to the estimated position.
    
    xyz: [N, 3] Points relative to estimated position
    K: [3, 3] Camera matrix
    RT: [3, 4] Transformation matrix
    """
    # Get the estimated position (translation part of RT)
    est_position = RT[:, 3]
    
    # Convert relative coordinates to absolute coordinates
    xyz_abs = xyz + est_position
    
    # Project using standard projection
    xyz = np.dot(xyz_abs, K.T)
    xy = xyz[:, :2] / xyz[:, 2:]
    return xy, xyz_abs

def draw_axes_correct(image, camera_matrix, est_pose):
    """ Draw the axis and a labeled point on the image. """
    # Define the 3D points for the axes
    axis_points_3d = np.array([
        [0, 0, 0],  # Origin (center of the object)
        [75, 0, 0],  # X-axis
        [0, 75, 0],  # Y-axis
        [0, 0, 75]   # Z-axis
    ])

    # Project the 3D points to 2D
    points_2d, _ = project_relative(axis_points_3d, camera_matrix, est_pose)
    
    origin = tuple(points_2d[0].astype(int))
    x_axis = tuple(points_2d[1].astype(int))
    y_axis = tuple(points_2d[2].astype(int))
    z_axis = tuple(points_2d[3].astype(int))

    # Red for x-axis
    cv2.line(image, origin, x_axis, (255, 0, 0), 2)
    cv2.putText(image, 'X', x_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Green for y-axis
    cv2.line(image, origin, y_axis, (0, 255, 0), 2)
    cv2.putText(image, 'Y', y_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Blue for z-axis
    z_label_pos = (int(z_axis[0]), int(z_axis[1] - 10))
    cv2.line(image, origin, z_axis, (0, 175, 255), 2)
    cv2.putText(image, 'Z', z_label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 175, 255), 2)

def draw_bb_inference(
    gt_poses,
    obj_dict,
    obj_list,
    n,
    img, # [480, 640, 3]
    estimated_poses, # [8, 3, 4]
    cuboids, # [8, 1, 8, 3]
    camera_matrix, # [1, 3, 3]
    path,
    file_prefix,
    gt_pose=None, # [8, 1, 3, 4] or [8, 3, 4] (will be reshaped to latter)
    normal=[0.5, 0.5],):
    """Draws bounding boxes and keypoints on images and saves them."""

    colors = {'blue': (255, 0, 0), 'red': (220,20,60), 'white': (255, 255, 255)}
    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 0.6
    # Create the output directory if it doesn't exist
    os.makedirs(path, exist_ok=True)
    
    # Create a separate directory for coordinate files
    coord_dir = os.path.join(path, "coordinates")
    os.makedirs(coord_dir, exist_ok=True)
    
    # Define coordinate output path
    coord_output_path = os.path.join(coord_dir, f"img_{n}_coordinates.txt")

    with open(coord_output_path, "w") as file:
        file.write("Object Detection Coordinates\n")
        file.write("=" * 50 + "\n\n")
        
    #  Converts normalized image (0-1 range) back to 8-bit (0-255) and creates a copy (img_cuboids) to avoid modifying the original image
    img_keypoints = tf.cast(((img * normal[1]) + normal[0]) * 255, dtype=tf.uint8).numpy()
    img_cuboids = img_keypoints.copy()

    # Ensures that poses with near values are skipped
    eps = 1e-4
    
    # Reshapes pose matrix into [8, 3, 4] → [Objects, Rotation + Translation] e.g. 3x3 rotation, 3x1 translation
    estimated_poses = np.reshape(estimated_poses, (8, 3, 4))
    
    # Extracts pose and cuboid for each object
    for obj_idx, obj_pose in enumerate(estimated_poses):
        inst_idx = 0
        obj_pose_est = estimated_poses[obj_idx]
        instance_cuboids = cuboids[obj_idx][inst_idx]
        
        # Draw BB (white bounding box represents the estimated pose)
        valid_est = np.abs(np.sum(obj_pose_est)) > eps # True if pose valid e.g. not near zero
        if valid_est: 
            transformed_cuboid_points2d, _ = project(instance_cuboids, camera_matrix, obj_pose_est)   
            transformed_cuboid_points2d = np.reshape(transformed_cuboid_points2d, (8,2))
            draw_bb(transformed_cuboid_points2d, img_cuboids, (255, 255, 255))
            #draw_axes(img=img_cuboids, keypoints=transformed_cuboid_points2d)
            draw_axes_correct(img_cuboids, camera_matrix, obj_pose_est)
            
        else: 
            # print(obj_idx)
            # print('skipped obj est')
            continue

        # Ground Truth (GT) --> if ground truth is avaliable, draw blue BB
        if gt_pose is not None: 
            gt_pose = np.reshape(gt_pose, (8, 3, 4))
            instance_pose_gt = gt_poses[obj_idx][inst_idx]
            valid_gt = np.abs(np.sum(instance_pose_gt)) > eps
            if valid_gt: 
                gt_pose_est = gt_pose[obj_idx]
                transformed_cuboid_points2d_gt, _ = project(instance_cuboids,camera_matrix, gt_pose_est)   
                draw_bb(transformed_cuboid_points2d_gt, img_cuboids, (255, 0, 0))
                draw_axes(img=img_cuboids, keypoints=transformed_cuboid_points2d)
            else: 
                # print('skipped obj')
                continue
                
                
    # Label each object on top of the object's bounding box
    for obj_idx, obj_pose in enumerate(estimated_poses):
        inst_idx = 0
        obj_pose_est = estimated_poses[obj_idx]
        instance_cuboids = cuboids[obj_idx][inst_idx]
        
        # Draw bb - ESTIMATED
        valid_est = np.abs(np.sum(obj_pose_est)) > eps
        if valid_est:
            # Project the 3D cuboid onto the 2D image
            transformed_cuboid_points2d, _ = project(instance_cuboids, camera_matrix, obj_pose_est)   
            transformed_cuboid_points2d = np.reshape(transformed_cuboid_points2d, (8,2))
            
            # Retrieve the object name from the dictionary
            text = obj_dict[obj_list[obj_idx]]
            thickness = 2
            color = colors['white']

            # Get center for coordinate logging
            center = np.mean(transformed_cuboid_points2d, axis=0)
            center = [int(i) for i in center]

            # Find the top-most point of the bounding box
            top_y = np.min(transformed_cuboid_points2d[:, 1])
            center_x = np.mean(transformed_cuboid_points2d[:, 0])

            # Position the label above the bounding box
            label_position = (int(center_x), int(top_y - 10))  # 10 pixels above the top

            # Label the object at the center of its bounding box
            img_test2 = cv2.putText(img_cuboids, 
                                   text, 
                                   label_position, #[50, 100], 
                                   fontFace = font, 
                                   fontScale = fontScale, 
                                   color = color, 
                                   thickness = thickness)
            
            # Label the estimated pose center with a small marker
            marker_color = (255, 255, 0)  # Yellow marker for visibility
            img_cuboids = cv2.circle(
                img_cuboids, 
                tuple(center),  # Marker at center
                radius=4, 
                color=marker_color, 
                thickness=-1  # Fill the circle
            )
            # Write to file
            obj_name = obj_dict[obj_list[obj_idx]]
            with open(coord_output_path, "w") as file:
                file.write(f"Object {obj_idx+1}: {obj_name}\n")
                file.write(f"2D Center coordinates (x,y): {center}\n")
                file.write(f"Full pose matrix (in camera frame):\n{obj_pose_est}\n")
                file.write("-" * 50 + "\n\n")
        

    # Save image
    os.makedirs(path, exist_ok=True)
    img_cuboids = Image.fromarray((img_cuboids).astype("uint8"))
    #img_cuboids.save(path + "/" + str(file_prefix) + "_cuboids_all.png")
    img_cuboids.save(path + "/" + str(n) + ".png")
    
    '''
    # Uses matplotlib to display the image
    #img2 = img_test2[:,:,::-1]
    img2 = img_cuboids
    plt.figure(figsize=(10*2,6*2))
    plt.imshow(img2)
    cv2.destroyAllWindows()
    '''
    


if __name__ == "__main__":
    main()
