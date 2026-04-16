# GaitInsight

## Overview
GaitInsight is a computer vision prototype for gait analysis developed as an early-stage exploration in digital health, movement analytics, and applied AI. The system processes either pre-recorded walking videos or a live webcam stream, estimates body pose, extracts lower-limb movement signals, and generates structured gait summaries from those signals.

Beyond pose detection itself, the project explores a more research-oriented question: how low-level pose coordinates can be transformed into interpretable movement descriptors. In this repository, joint trajectories, symmetry measures, and temporal patterns are treated as intermediate signals that can be aggregated into higher-level indicators of gait behavior and functional movement quality.

This positions the project not simply as a video-processing implementation, but as a prototype pipeline that bridges raw pose estimation outputs and interpretable behavioral or functional descriptors. The current system is intended as an exploratory, non-clinical prototype with potential relevance to digital health, preventive screening concepts, mobility monitoring, and broader risk-analysis workflows.

## Problem Statement
Human gait contains useful information about mobility, coordination, balance, compensation patterns, and functional movement quality. Changes in gait may reflect fatigue, reduced stability, musculoskeletal imbalance, injury-related adaptation, or other broader changes in how a person moves.

One of the central challenges in gait analysis is not only capturing movement, but interpreting it. Modern pose-estimation models can produce dense landmark coordinates frame by frame, but coordinates alone are not meaningful to end users. The technically interesting step is converting raw visual and pose data into interpretable descriptors such as asymmetry, rhythm irregularity, movement consistency, or signals suggestive of instability.

Manual gait assessment can be time-consuming, subjective, and difficult to scale consistently. This project explores how a lightweight computer vision pipeline can move from frame-level pose landmarks to structured, interpretable gait descriptors that support exploratory movement analysis in a more repeatable way.

## Features
- Video-based gait analysis from local files
- Real-time webcam-based gait capture
- Pose estimation using MediaPipe Pose
- Lower-limb landmark tracking and filtering
- Heuristic feature engineering from joint trajectories
- Quality checks for visibility, frame count, motion, and recording duration
- Structured JSON outputs for recorded sessions
- CSV export for batch video analysis
- Rule-based gait interpretation with transparent metric breakdown
- Console-based session reporting

## Tech Stack
- Python
- OpenCV for video capture, frame handling, and visualization
- MediaPipe Pose for body landmark detection and tracking
- NumPy for numerical operations
- SciPy for smoothing and peak-based temporal analysis
- Pandas for tabular aggregation and CSV export

## System Architecture
The repository is organized as a small end-to-end gait analysis pipeline with separate paths for offline video processing and real-time webcam use.

Core modules:
- `main.py` handles command-line execution for single-video analysis, directory-level processing, and batch CSV export.
- `gait_analysis.py` performs offline pose extraction, frame validation, feature computation, and heuristic gait interpretation.
- `main_cam.py` orchestrates the real-time webcam workflow, including capture, recording, analysis, and result persistence.
- `camera_handler.py` initializes the webcam and verifies that pose landmarks can be detected before recording starts.
- `data_recorder.py` records valid movement frames from the webcam stream.
- `gait_analyzer.py` applies the real-time gait analysis logic.
- `report_generator.py` prints a readable summary of session-level outputs.

Data and result directories:
- `video_samples/` contains sample walking videos used during development.
- `json_coordinates/` stores recorded landmark trajectories from webcam sessions.
- `web_cam_results/` stores session-level gait analysis summaries in JSON format.
- `results/` contains CSV outputs for multi-video analysis runs.

## How It Works (Pipeline)
1. Input
   - The system accepts either a local video file or a live webcam stream.
   - The intended scenario is a single visible subject walking in view of the camera.

2. Pose detection
   - Each frame is processed with MediaPipe Pose.
   - The pipeline estimates full-body landmarks in normalized image coordinates.

3. Keypoint extraction
   - The analysis focuses on landmarks most relevant to gait interpretation, including the shoulders, hips, knees, ankles, foot index points, and nose for coarse body-scale normalization.
   - Frames are filtered using landmark visibility constraints.

4. Feature engineering
   - The system derives interpretable gait-related descriptors from the pose stream, including:
   - normalized step width
   - hip abduction symmetry
   - foot angle symmetry
   - left-right knee movement correlation
   - average step time
   - step time variability
   - ankle trajectory asymmetry

5. Heuristic analysis
   - Derived features are compared against predefined threshold ranges.
   - Individual deviations are combined into an aggregate deviation score.
   - The session is assigned a simple traffic-light output category: `green`, `yellow`, or `red`.

6. Output generation
   - Offline analysis returns structured results and can export CSV summaries.
   - Webcam sessions save both raw landmark coordinates and session-level JSON analysis files.

## Design Approach
This project uses heuristic, rule-based analysis intentionally rather than starting with a machine learning classifier.

The main reason is interpretability. A transparent baseline makes it easier to inspect how each movement descriptor contributes to the final result, trace unexpected behavior back to specific metrics, and reason about the strengths and weaknesses of the pipeline. This is especially useful in early-stage digital health and behavioral analytics work, where explainability and error inspection matter as much as raw automation.

The rule-based design also reflects a systems-engineering mindset: before training predictive models, it is valuable to understand what the underlying motion signals look like, which handcrafted descriptors are stable enough to use, and how pose-tracking noise affects downstream interpretation. In that sense, the current implementation serves as a readable baseline for future ML-based extensions rather than as a substitute for them.

## Example Output
The repository produces two main output types.

1. Landmark trajectory JSON
   - A sequence of frames
   - Each frame contains 33 pose landmarks
   - Each landmark is stored as normalized `[x, y, z]` coordinates

2. Session summary JSON or batch CSV
   - Total frames processed
   - Frames with valid joint data
   - Frames identified as movement or walking frames
   - Frame proportion and visibility summary
   - Estimated video duration
   - Suitability or quality status
   - Gait category and interpretation message
   - Derived descriptors such as:
   - `avg_normalized_step_width`
   - `avg_abduction_symmetry`
   - `avg_foot_symmetry`
   - `knee_correlation`
   - `average_step_time`
   - `step_time_variability`
   - `total_deviation`
   - per-metric deviation details

Example structure:

```json
{
  "total_frames": 90,
  "joint_data_frames": 90,
  "walking_frames": 89,
  "frame_proportion": 0.99,
  "avg_landmark_visibility": 0.50,
  "video_duration_seconds": 3.0,
  "suitability_status": "Suitable",
  "gait_category": "yellow",
  "gait_message": "Moderate gait deviations detected.",
  "avg_normalized_step_width": 0.13,
  "avg_abduction_symmetry": 0.02,
  "avg_foot_symmetry": 0.03,
  "knee_correlation": -0.70,
  "average_step_time": 0.40,
  "step_time_variability": 0.21,
  "total_deviation": 0.39,
  "deviations": {
    "step_width": 0.0,
    "abduction_symmetry": 0.0,
    "foot_symmetry": 0.0,
    "knee_symmetry": 0.99,
    "rhythm": 0.0,
    "rhythm_variability": 1.97,
    "asymmetry": 0.0
  }
}
```

## Use Cases
- Exploratory movement analysis in computer vision or digital health research
- Feature engineering for downstream health analytics pipelines
- Early proof-of-concept work on remote mobility assessment
- Digital phenotyping experiments using movement as one behavioral signal
- Transparent baseline development before training statistical or ML models
- Prototype support for insurance or risk-scoring workflows where gait-related movement features would be only one input among many

In realistic digital health systems, gait-derived signals would usually be interpreted alongside other sources such as questionnaires, wearable data, or personal history rather than in isolation.

## Limitations
- This project is a prototype and is not clinically validated.
- It is not a medical device and should not be used for diagnosis, treatment, or clinical decision-making.
- The analysis is heuristic and threshold-based rather than learned from a validated dataset.
- Results are sensitive to video quality, camera position, subject distance, lighting, occlusion, and clothing.
- Pose estimation errors directly affect all downstream features.
- The implementation assumes a single visible subject and controlled recording conditions.
- Thresholds and interpretation rules are experimental and should be treated as research-oriented design choices.
- The webcam workflow is desktop/OpenCV-window based and includes some environment-specific behavior.

## Future Improvements
- Introduce ML-based gait pattern modeling after establishing a transparent baseline
- Add anomaly detection for unusual movement signatures
- Evaluate handcrafted descriptors against labeled datasets
- Improve camera normalization and viewpoint robustness
- Extend the pipeline to support side-view or multi-view analysis
- Add longitudinal session comparison and trend visualization
- Integrate movement descriptors with broader multimodal health or behavioral data sources

## Installation
Create a Python environment and install the project dependencies listed in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
### Video mode
Analyze a single video:

```bash
python main.py path/to/video.mp4
```

Analyze all videos in a directory and save a CSV summary:

```bash
python main.py --dir path/to/video_folder -o gait_results.csv
```

Run batch analysis across the directories configured in `main.py`:

```bash
python main.py --all -o gait_results.csv
```

### Webcam mode
Start the live webcam workflow:

```bash
python main_cam.py
```

Typical session flow:
- stand several meters from the camera
- place the camera approximately at hip level
- begin recording when prompted
- walk forward while remaining visible in frame
- stop after enough valid frames have been captured

Keyboard controls used by the real-time workflow:
- `s` to start recording
- `f` to finish early after enough valid frames are collected
- `q` to quit
- `n` to retry after a session
- `e` to exit after a session

## Notes
This repository is best understood as a research-oriented computer vision prototype exploring how pose trajectories can be converted into interpretable descriptors of human movement. Its main contribution is not pose estimation alone, but the surrounding analysis logic: signal filtering, feature engineering, heuristic interpretation, and structured output generation for applied movement analytics.

The project is suitable for portfolio presentation and academic discussion in areas such as digital health, AI, data science, and movement analysis. It should not be interpreted as a validated clinical assessment system.
