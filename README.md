# 6D Pose Estimation for Visual Servoing: CASAPose vs. YOLOv5-6D

Final-year project, BEng, The University of Manchester (2024–25).

This project benchmarks two learning-based 6D object pose estimators, **CASAPose** and **YOLOv5-6D**, for use in a position-based visual servoing (PBVS) grasping pipeline. I built a common evaluation pipeline for both models on the LINEMOD-Occluded test set, and a Blender simulation loop that renders a live scene and runs pose estimation on it in real time.

<p align="center">
  <img src="docs/media/casapose_blender_live.gif" width="49%" alt="CASAPose running live on frames rendered by Blender">
  <img src="docs/media/yolov5_blender_live.gif" width="49%" alt="YOLOv5-6D running live on frames rendered by Blender">
</p>
<p align="center"><em>Live pose estimation on a Blender-rendered scene. Left: CASAPose. Right: YOLOv5-6D.</em></p>

## Key results

Evaluated on the LINEMOD-Occluded (LM-O) test images. A pose counts as correct when its ADD error is within the given percentage of the object's diameter: 10% is the strictest test, 20% the most lenient.

| Object | Threshold | CASAPose | YOLOv5-6D |
|---|---|---|---|
| **Ape** | 10% | 39.7% | **40.1%** |
| | 15% | 56.3% | **61.5%** |
| | 20% | 66.4% | **74.8%** |
| **Driller** | 10% | 64.5% | **74.8%** |
| | 15% | 78.7% | **85.6%** |
| | 20% | 85.3% | **90.5%** |
| **Speed** | Ape | 9.3 FPS | **19.5 FPS** |
| | Driller | 9.2 FPS | **16.3 FPS** |

### Key finding: accuracy vs. speed

- **On ape and driller, YOLOv5-6D wins on both accuracy and speed.** It is 0.4 to 10 percentage points more accurate at every threshold and runs about 2× faster.
- **CASAPose's strength is heavy occlusion.** On the more occluded LM-O objects it is clearly ahead at 20%: duck 69.0% vs 10.3%, can 86.9% vs 41.8%, holepuncher 81.5% vs 67.8% (full logs in the zips below). Every visible pixel of the object votes for its keypoints, so partial views still give a usable pose.
- **For real-time use, YOLOv5-6D is the better fit.** At roughly twice the frame rate, its estimate updates more often and follows the moving object more smoothly in the live Blender loop.
- **For PBVS this is a trade-off.** CASAPose suits slower, precise grasps in clutter. YOLOv5-6D suits control loops that need frequent pose updates on objects that are mostly visible.

### Where the error comes from

Breaking each estimate into translation along the camera axes and rotation shows that **depth is the main source of error for both models**. The table gives medians over all frames.

| | CASAPose ape | YOLOv5-6D ape | CASAPose driller | YOLOv5-6D driller |
|---|---|---|---|---|
| Sideways error (x / y) | 4.1 / 3.6 mm | 3.5 / 3.2 mm | 4.3 / 4.2 mm | 2.9 / 3.3 mm |
| **Depth error (z)** | **15.6 mm** | **16.4 mm** | **18.6 mm** | **14.4 mm** |
| Share of translation error along depth | 85% | 90% | 88% | 88% |
| Rotation error | 7.4° | 4.3° | 3.7° | 3.2° |
| Frames with rotation error > 15° | 19.2% | 2.7% | 6.2% | 3.6% |

- **Depth dominates.** Depth error is 4 to 5 times the sideways error, about 2% of the object's distance from the camera. Translation accounts for over 90% of the ADD error, so getting depth right matters more than orientation.
- **CASAPose has large depth outliers and a bias.** Its mean depth error (43 to 49 mm) is far above its median, and it tends to place objects too far from the camera (mean +30 to +35 mm). YOLOv5-6D's depth errors are smaller and less biased.
- **Orientation is mostly good, but CASAPose has a long tail on the ape.** Typical rotation error is 3° to 7°, but 19% of CASAPose's ape frames are off by more than 15°. The ape is small and lightly textured, so a few wrong keypoint votes can flip the estimated orientation.

### Possible improvements

**Depth (both models)**
- **Use the depth image.** LM-O includes depth maps. Refining each pose against the depth map with ICP would remove most of the depth error, since RGB-only methods have to infer distance from the object's apparent size.
- **Add a refinement stage.** A render-and-compare refiner (such as DeepIM or CosyPose) iteratively corrects the pose and is particularly effective along depth.
- **Refine the PnP solution.** Run RANSAC to reject bad keypoints, then a Levenberg-Marquardt refinement over all inliers, instead of a single PnP solve.
- **Use higher input resolution for small objects.** A one-pixel keypoint error on a small, distant object becomes a large depth error.

**Orientation and outliers**
- **CASAPose:** filter low-confidence estimates (for example by raising the minimum number of voting pixels), and check the camera intrinsics and object scale to remove the consistent depth bias.
- **YOLOv5-6D:** predict more keypoints than the 8 bounding-box corners and centroid, and train with occlusion augmentation or synthetic cluttered renders (for example from BlenderProc), since the per-object networks were trained on LINEMOD images, which have little occlusion. This targets its weak results on duck and can.

**For real-time PBVS**
- **Add temporal filtering.** A Kalman filter over consecutive poses would smooth frame-to-frame jitter and reject single-frame outliers, which helps the slower CASAPose most.

<details>
<summary>How the numbers were computed</summary>

- Accuracy = correct poses / frames processed. Object diameter is taken from the object's 3D bounding box.
- The error breakdown uses every frame of the 20% runs. Translation errors are in the camera frame (z = depth). Rotation error is the angle between the estimated and ground-truth rotation matrices.
- FPS is the mean per-frame inference rate across the three threshold runs for each object.
- CASAPose uses one multi-object network (8 objects). YOLOv5-6D uses one trained network per object.
- The two models processed different numbers of ape frames (1104 vs 917). Both processed all 1200 driller frames.
- The YOLOv5-6D can, duck and holepuncher figures quoted above were logged at 10% and recalculated at 20% from the per-frame ADD errors with the same rule as the evaluation script.
- Full per-frame logs (pose errors, timing and estimated poses for every frame) are in [`casapose/output_report/full_set_tests_good_error.zip`](casapose/output_report/full_set_tests_good_error.zip) and [`YOLOv5-6D-Pose/output/full_set_tests_good_error.zip`](YOLOv5-6D-Pose/output/full_set_tests_good_error.zip). The result images are left out to keep the zips small enough for GitHub.
</details>

### Example outputs

The same LM-O frames run through both models. Each image shows the estimated 3D bounding box and pose axes against the ground truth.

| | CASAPose | YOLOv5-6D |
|---|---|---|
| **Driller** | <img src="docs/media/casapose_driller.jpg" width="400" alt="CASAPose result on the driller"> | <img src="docs/media/yolov5_driller.jpg" width="400" alt="YOLOv5-6D result on the driller, same frame"> |
| **Ape** | <img src="docs/media/casapose_ape.jpg" width="400" alt="CASAPose result on the ape"> | <img src="docs/media/yolov5_ape.jpg" width="400" alt="YOLOv5-6D result on the ape, same frame"> |

## What I built

The two models come from their original authors (see [Credits](#credits)). Everything below is my own work on top of them.

### 1. Common evaluation pipeline for both models

| File | What it does |
|---|---|
| [`casapose/test_inference_lmo_report.py`](casapose/test_inference_lmo_report.py) | Runs CASAPose over the LM-O test set and produces the report metrics |
| [`YOLOv5-6D-Pose/detect_lmo_report.py`](YOLOv5-6D-Pose/detect_lmo_report.py) | Same evaluation for YOLOv5-6D, so both models are scored identically |

Both scripts:
- read LM-O ground-truth poses and compare them with each estimate
- compute ADD error, rotation error (degrees) and translation error (mm) per frame
- score correctness at 10%, 15% and 20% of the object diameter
- log per-frame inference time, FPS and failed detections
- save overlay images with the estimated and ground-truth boxes and pose axes

### 2. Blender simulation loop

A Blender scene (`casapose/DATAPATH/lmo_blender_drill2/drill_only.blend`) holds the LINEMOD driller and a camera matched to the models' 640 × 480 input. A script inside the `.blend` file renders the camera view to `live_stream.jpg` at 5 FPS, and the real-time scripts read that frame, estimate the pose and draw it live. Moving the object in Blender updates the estimate immediately, as in the GIFs above.

**Why 5 FPS:** Blender's renderer and the pose network ran on the same laptop and shared its GPU. Rendering faster than 5 FPS left too little GPU time for inference, so 5 FPS was the highest rate the hardware could sustain while keeping both running. The render rate is set by `fps` in the script inside the `.blend` file and can be raised on a faster machine.

| File | What it does |
|---|---|
| [`casapose/test_inference_blender_real_time.py`](casapose/test_inference_blender_real_time.py) | Live CASAPose inference on the Blender stream |
| [`YOLOv5-6D-Pose/detect_blender_real_time.py`](YOLOv5-6D-Pose/detect_blender_real_time.py) | Live YOLOv5-6D inference on the same stream |
| [`casapose/test_inference_blender.py`](casapose/test_inference_blender.py) | Batch CASAPose inference on saved Blender renders |
| [`YOLOv5-6D-Pose/detect_blender.py`](YOLOv5-6D-Pose/detect_blender.py) | Batch YOLOv5-6D inference on saved Blender renders |
| [`casapose/blender_python_scripts/`](casapose/blender_python_scripts/) | Run inside Blender: export the camera intrinsic and extrinsic matrices and the object's pose |
| [`casapose/validate_blender_3D_to_2D_projection.py`](casapose/validate_blender_3D_to_2D_projection.py) | Checks the Blender-to-OpenCV camera convention by projecting known 3D points into the rendered image |
| [`YOLOv5-6D-Pose/blender/blender_camera.json`](YOLOv5-6D-Pose/blender/blender_camera.json) | Blender camera intrinsics in YOLOv5-6D's format |

### 3. Smaller changes to the original code

- Added a `draw_axes` helper to CASAPose's `casapose/utils/draw_utils.py` to draw pose axes on images.
- Set up separate, reproducible Conda environments for each model (`casapose/environment.yml`, `YOLOv5-6D-Pose/requirements_gpu.txt`).
- Added an SSL certificate helper (`casapose/util_scripts/certificates.py`) for the pretrained-model download.

## Repository structure

```
Third_Year_Project/
├── casapose/                     # CASAPose (original) + my evaluation and Blender scripts
│   ├── test_inference_lmo_report.py
│   ├── test_inference_blender*.py
│   ├── blender_python_scripts/
│   ├── output_report/            # Per-frame LM-O result logs (zip)
│   └── DATAPATH/
│       ├── lmo_report_test/      # LM-O test images used for the report
│       └── lmo_blender_drill2/   # Blender scene and sample renders
├── YOLOv5-6D-Pose/               # YOLOv5-6D (original) + my evaluation and Blender scripts
│   ├── detect_lmo_report.py
│   ├── detect_blender*.py
│   ├── blender/
│   └── output/                   # Per-frame LM-O result logs (zip)
└── docs/media/                   # Images and GIFs used in this README
```

## Running it

Each model has its own Conda environment. Follow the setup in [`casapose/README.md`](casapose/README.md) and [`YOLOv5-6D-Pose/README.md`](YOLOv5-6D-Pose/README.md).

```bash
git clone https://github.com/rram3n/uom_yr3_project_pose_estimate.git
```

**LM-O evaluation**
```bash
cd casapose
conda activate casapose
python test_inference_lmo_report.py
```
```bash
cd YOLOv5-6D-Pose
conda activate yolov5-6d
python detect_lmo_report.py
```

**Live Blender demo**
1. Open `casapose/DATAPATH/lmo_blender_drill2/drill_only.blend` in Blender 4.3 and run the live-render script from its Text Editor. It starts writing `live_stream.jpg` next to the `.blend` file.
2. In a second terminal, run one of the real-time scripts:
   ```bash
   cd casapose && conda activate casapose && python test_inference_blender_real_time.py
   ```
   ```bash
   cd YOLOv5-6D-Pose && conda activate yolov5-6d && python detect_blender_real_time.py
   ```
3. Move or rotate the driller in Blender and watch the estimate follow it. Press `q` to quit.

**Data and weights:** the LINEMOD datasets are too large for GitHub and are kept as zips outside the repo. Download LINEMOD and the pretrained weights from the original projects linked below.

## Credits

- **CASAPose**: N. Gard, A. Hilsmann, P. Eisert, *CASAPose: Class-Adaptive and Semantic-Aware Multi-Object Pose Estimation*, BMVC 2022. [Project page](https://bmvc2022.mpi-inf.mpg.de/899/) · [Paper](https://iphome.hhi.de/gard/papers/bmvc2022_gard_hilsmann_eisert.pdf)
- **YOLOv5-6D-Pose**: C. Viviers et al. [github.com/cviviers/YOLOv5-6D-Pose](https://github.com/cviviers/YOLOv5-6D-Pose)
- **LINEMOD / LINEMOD-Occluded** datasets, via the [BOP benchmark](https://bop.felk.cvut.cz/datasets/)

Each model folder keeps its original license.
