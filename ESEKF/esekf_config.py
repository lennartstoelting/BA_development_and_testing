from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent  # ESEKF/

# lab recordings (Neon export), one folder per recording with imu.csv, scene video, calibration.bin, ...
RECORDINGS_DIR = (
    PROJECT_ROOT.parent / "lab_recordings" / "test_6_24.11_großer Test, 4 Szenarien"
)
IMU_FILE_NAME = "imu.csv"
SCENE_VIDEO_FILE_NAME = "Neon Scene Camera v1 ps1.mp4"
# one int64 timestamp (ns) per video frame, written by the Neon
SCENE_VIDEO_TIMESTAMPS_FILE_NAME = "Neon Scene Camera v1 ps1.time"
CALIBRATION_FILE_NAME = "calibration.bin"

# face detection: MediaPipe canonical face model (3D points for solvePnP) and InspireFace model pack
FACE_MODEL_FILE = PROJECT_ROOT / "assets" / "canonical_face_model_shortened.obj"
INSPIREFACE_MODEL_DIR = Path(
    "~/.inspireface/ms/models/tunmxy--InspireFace/snapshots/master/Pikachu"
).expanduser()

# out/filter_funcs/ for the recording independent pkl,
# out/intermediate tests/<recording name>/ for single test runs (run_filter.py, run_face_detection.py, ...)
OUTPUT_DIR = PROJECT_ROOT / "out"
FILTER_FUNCS_DIR = OUTPUT_DIR / "filter_funcs"
INTERMEDIATE_TESTS_DIR = OUTPUT_DIR / "intermediate tests"
# out/version results/<version>/<recording name>/ for the runs of scripts/evaluation/batch_runs_in_parallel/batch_run_filter.py
VERSION_RESULTS_DIR = OUTPUT_DIR / "version results"
# out/preprocessed_gt/<recording name>/ for the OptiTrack ground truth, written by scripts/evaluation/batch_runs_in_parallel/one_time_data_preparations/preprocess_ground_truth.py
PREPROCESSED_GROUND_TRUTH_DIR = OUTPUT_DIR / "preprocessed_gt"
IMU_HISTORY_FILE_NAME = (
    "imu_history_110hz.csv"  # one row per imu sample, imu state only
)
FILTER_HISTORY_FILE_NAME = (
    "filter_history_30hz.csv"  # one block per video frame, imu and all speakers
)
VELOCITY_CORRECTION_LOG_FILE_NAME = (
    "velocity_correction_log_110hz.csv"  # one row per imu sample that passed the gravity gate
)
FACE_DETECTIONS_FILE_NAME = "face_detections.csv"

# out/version results/<version>/<recording name>/read_only_data/: the batch run results and, after
# postprocess_filter_results.py and postprocess_ground_truth.py (scripts/evaluation/batch_runs_in_parallel/), predictions and ground truth of the same run, the evaluation only reads from here
DATA_DIR_NAME = "read_only_data"
# out/version results/<version>/<recording name>/evaluation/global/ and .../local/: evaluation results,
# the same file names in both, the folder says which frame of reference
EVALUATION_DIR_NAME = "evaluation"
GLOBAL_DIR_NAME = "global"
LOCAL_DIR_NAME = "local"
PRED_GLOBAL_FILE_NAME = (
    "pred_global_30hz.csv"  # filter history without the tentative speakers
)
PRED_LOCAL_FILE_NAME = (
    "pred_local_30hz.csv"  # the same, in the IMU frame of every video frame
)
GT_GLOBAL_FILE_NAME = "gt_global.csv"
GT_LOCAL_FILE_NAME = "gt_local.csv"
GT_GLOBAL_ALIGNED_FILE_NAME = (
    "gt_global_aligned.csv"  # origin and yaw aligned with the filter start
)
# pred and gt file of each frame of reference, evaluation subfolder name -> (pred file, gt file)
PRED_AND_GT_FILES = {
    GLOBAL_DIR_NAME: (PRED_GLOBAL_FILE_NAME, GT_GLOBAL_ALIGNED_FILE_NAME),
    LOCAL_DIR_NAME: (PRED_LOCAL_FILE_NAME, GT_LOCAL_FILE_NAME),
}

# dilled functions, discrete time (used by the filter) and continuous time (observability)
DISCRETE_FILTER_FUNCS_FILE = FILTER_FUNCS_DIR / "discrete_filter_funcs.pkl"
CONTINUOUS_FILTER_FUNCS_FILE = FILTER_FUNCS_DIR / "continuous_filter_funcs.pkl"

# files the dilled filter functions are derived from, if one of them changes,
# both pkl are outdated and dill_kinematics_and_matrices.py has to run again
FILTER_FUNCS_SOURCES = [
    PROJECT_ROOT / "modules" / "definitions" / "constants.py",
    PROJECT_ROOT / "modules" / "definitions" / "filter_defs.py",
    PROJECT_ROOT / "modules" / "definitions" / "helper_funcs.py",
    PROJECT_ROOT / "modules" / "definitions" / "imu_kinematics_sym.py",
    PROJECT_ROOT / "modules" / "definitions" / "speaker_kinematics_sym.py",
    PROJECT_ROOT / "scripts" / "dill_kinematics_and_matrices.py",
]
