# 6D Pose Estimation for Visual Servoing: CASAPose vs. YOLOv5-6D

Final-year project, BEng, The University of Manchester (2024–25).

This project benchmarks two learning-based 6D object pose estimators, **CASAPose** and **YOLOv5-6D**, for use in a position-based visual servoing (PBVS) grasping pipeline. I built a common evaluation pipeline for both models on the LINEMOD-Occluded test set, and a Blender simulation loop that renders a live scene and runs pose estimation on it in real time.

<p align="center">
  <img src="docs/media/casapose_blender_live.gif" width="49%" alt="CASAPose running live on frames rendered by Blender">
  <img src="docs/media/yolov5_blender_live.gif" width="49%" alt="YOLOv5-6D running live on frames rendered by Blender">
</p>
<p align="center"><em>Live pose estimation on a Blender-rendered scene. Left: CASAPose. Right: YOLOv5-6D.</em></p>

## Key results

Evaluated on the LINEMOD-Occluded (LM-O) test images. A pose counts as correct when its ADD error is within 20% of the object's diameter.

| Object | CASAPose | YOLOv5-6D |
|---|---|---|
| Ape | 66.4% | **74.8%** |
| Can | **86.9%** | 41.8% |
| Driller | 85.3% | **90.5%** |
| Duck | **69.0%** | 10.3% |
| Holepuncher | **81.5%** | 67.8% |
| **Mean** | **77.8%** | 57.0% |
| **Average speed** | 9.2 FPS | **17.2 FPS** |

### Key finding: accuracy vs. speed

- **CASAPose is the more accurate model.** It averages 77.8% against 57.0% and holds up far better when objects are heavily occluded (duck, can, holepuncher), because every visible pixel of the object votes for its keypoints, while YOLOv5-6D regresses them directly from the detection.
- **YOLOv5-6D is better for real-time use.** It runs about 1.9× faster, so in the live Blender loop its estimate updates more often and follows the moving object more smoothly. It is also slightly more accurate on the less occluded ape and driller.
- **For PBVS this is a direct trade-off.** CASAPose suits slower, precise grasps in clutter. YOLOv5-6D suits control loops that need frequent pose updates.

<details>
<summary>How the numbers were computed</summary>

- Accuracy = correct poses / frames processed. A pose is correct when its ADD error is within 20% of the object diameter, taken from the object's 3D bounding box.
- For YOLOv5-6D, the ape and driller figures come from the 20% runs. The can, duck and holepuncher runs were logged at 10%, so their 20% figures are recalculated from the per-frame ADD errors in the same logs with the same rule. That rule reproduces the logged ape and driller results exactly.
- FPS is the mean per-frame inference rate from each run's timing log.
- CASAPose uses one multi-object network (8 objects). YOLOv5-6D uses one trained network per object.
- The two models processed slightly different numbers of frames for some objects (for example ape: 1104 vs 917).
- Full per-frame logs (pose errors, timing and estimated poses for every frame, at 10%, 15% and 20%) are in [`casapose/output_report/full_set_tests_good_error.zip`](casapose/output_report/full_set_tests_good_error.zip) and [`YOLOv5-6D-Pose/output/full_set_tests_good_error.zip`](YOLOv5-6D-Pose/output/full_set_tests_good_error.zip). The result images are left out to keep the zips small enough for GitHub.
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
