"""
summary:
copy of run_filter_on_recording() (modules/filter_runtime/run_filter_on_recording.py) that never
opens the video, the InspireFace results of every frame come from the face detection cache
(written by scripts/evaluation/batch_runs_in_parallel/one_time_data_preparations/batch_detect_and_cache_faces_of_all_recordings.py),
solvePnP and everything after it run as usual, always over the whole recording

long version

The detection is deterministic (tested 2026-12-16), so the filter gets exactly the same faces as
in a run with the video, only faster. Runtime measurements still have to use the original
run_filter_on_recording(), the fps of this run are not comparable.

Differences to the original:
- no video, no InspireFace session: per frame the cached boxes, confidences and dense landmarks
  are turned into Face objects with face_from_dense_landmarks() (detect_faces_from_frame.py),
  the same function FaceDetector.detect() uses
- the frame timestamps come from the cache (identical to the .time file of the scene video, checked)
- always the whole recording, no cut_to_section, no print_unused_data_summary
Everything that does not depend on the cache is imported from the original
(load_or_redill_filter_funcs, COLUMNS_TO_KEEP_FROM_RAW_DATA), saving the histories stays with the
calling script (save_imu_history, save_filter_history in the original module).
"""

import json
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    CALIBRATION_FILE_NAME,
    IMU_FILE_NAME,
    INSPIREFACE_MODEL_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    FACE_DETECTION_CONFIDENCE_THRESHOLD,
    check_neon_calibration,
)
from modules.filter_runtime.detect_faces_from_frame import (
    LANDMARK_INDICES,
    face_from_dense_landmarks,
    load_landmark_vertices,
)
from modules.filter_runtime.filter_class import Filter
from modules.filter_runtime.run_filter_on_recording import (
    COLUMNS_TO_KEEP_FROM_RAW_DATA,
    load_or_redill_filter_funcs,
)


# ---------------------------------------------------------------------------
# filter run over one recording
# ---------------------------------------------------------------------------


def run_filter_on_recording_using_cached_face_detections(
    selected_recording_dir, cached_face_detections_file, progress_bar_position=0
):
    """
    runs the filter over the whole recording with the faces from cached_face_detections_file
    (out/cached_face_detections/<recording name>.npz), returns the finished filter and the time
    (time.perf_counter, in s) at which each video frame after the calibration was finished,
    same return values as run_filter_on_recording(),
    progress_bar_position: line of the progress bar, so parallel runs do not draw over each other
    """
    imu_data = pd.read_csv(selected_recording_dir / IMU_FILE_NAME, engine="python")[
        COLUMNS_TO_KEEP_FROM_RAW_DATA
    ]
    # int64 ns, iterrows would turn them into floats and round them
    imu_timestamps = imu_data["timestamp [ns]"].to_numpy()

    filter_funcs = load_or_redill_filter_funcs()
    esekf = Filter(filter_funcs)

    check_neon_calibration(selected_recording_dir / CALIBRATION_FILE_NAME)
    cached_frames = CachedFaceDetections(
        cached_face_detections_file, selected_recording_dir
    )
    frame_timestamps = cached_frames.frame_timestamps_ns

    # -----------------------------------------------------------------------
    # filter loop
    # -----------------------------------------------------------------------

    # two pointers: next imu sample and next video frame, whichever was recorded first is processed next,
    # at the same timestamp the imu sample goes first, the loop stops when either stream runs out
    imu_sample_index = 0
    video_frame_index = 0
    # only frames after the calibration, the others are only skipped
    frame_finished_times = []
    progress_bar = tqdm(
        total=len(frame_timestamps),
        unit=" frame",
        desc=selected_recording_dir.name,
        position=progress_bar_position,
    )
    try:
        while imu_sample_index < len(imu_data) and video_frame_index < len(
            frame_timestamps
        ):
            imu_sample_is_next = (
                imu_timestamps[imu_sample_index] <= frame_timestamps[video_frame_index]
            )

            # process imu sample

            if imu_sample_is_next:
                esekf.process_imu_sample(
                    imu_data.iloc[imu_sample_index], imu_timestamps[imu_sample_index]
                )
                imu_sample_index += 1
                continue

            # process video frame

            if not esekf.calibration_complete:
                # skipped, frame i of the cache is always timestamp i, nothing has to be kept in step
                video_frame_index += 1
                progress_bar.update(1)
                continue

            faces = cached_frames.faces_of_frame(video_frame_index)
            esekf.process_face_measurement(faces, frame_timestamps[video_frame_index])
            frame_finished_times.append(time.perf_counter())
            video_frame_index += 1
            progress_bar.update(1)

    finally:
        progress_bar.close()

    return esekf, frame_finished_times


# ---------------------------------------------------------------------------
# reading the cache
# ---------------------------------------------------------------------------


class CachedFaceDetections:
    """
    the cache of one recording, faces_of_frame(i) returns the same list of Face
    as FaceDetector.detect() would for video frame i
    """

    def __init__(self, cached_face_detections_file, recording_dir):
        if not cached_face_detections_file.is_file():
            raise FileNotFoundError(
                f"{cached_face_detections_file} does not exist, run "
                "scripts/evaluation/batch_runs_in_parallel/one_time_data_preparations/batch_detect_and_cache_faces_of_all_recordings.py first"
            )
        with np.load(cached_face_detections_file) as cache:
            self.metadata = json.loads(str(cache["metadata"]))
            self.frame_timestamps_ns = cache["frame_timestamps_ns"]
            self.faces_per_frame = cache["faces_per_frame"]
            self.boxes = cache["boxes"]
            self.confidences = cache["confidences"]
            # float32 in the cache, float64 as returned by get_face_dense_landmark
            self.dense_landmarks = cache["dense_landmarks"].astype(np.float64)
        check_cache_matches_recording(
            self.metadata,
            self.frame_timestamps_ns,
            recording_dir,
            cached_face_detections_file,
        )

        # the faces of frame i are the rows first_face_rows[i] ... first_face_rows[i] + faces_per_frame[i] - 1
        self.first_face_rows = np.cumsum(self.faces_per_frame) - self.faces_per_frame

        # for solvePnP, same 3D coords for all faces (as in FaceDetector.__init__)
        face_model_points = load_landmark_vertices()
        self.mediapipe_3D_object_points = np.array(
            face_model_points[LANDMARK_INDICES[:, 1]]
        )

    def faces_of_frame(self, frame_index):
        """one frame -> list of Face, faces where solvePnP fails are left out (as in FaceDetector.detect)"""
        first_face_row = self.first_face_rows[frame_index]
        faces = []
        for face_index in range(self.faces_per_frame[frame_index]):
            row = first_face_row + face_index
            detected_face = face_from_dense_landmarks(
                self.dense_landmarks[row],
                face_index,
                self.boxes[row].tolist(),
                float(self.confidences[row]),
                self.mediapipe_3D_object_points,
            )
            if detected_face is not None:
                faces.append(detected_face)
        return faces


def check_cache_matches_recording(
    metadata, frame_timestamps_ns, recording_dir, cached_face_detections_file
):
    """stops the run if the cache was made from another video, model or confidence threshold"""
    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    timestamps_from_video = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )
    mismatches = []
    if metadata["recording"] != recording_dir.name:
        mismatches.append(f"recording {metadata['recording']} != {recording_dir.name}")
    if metadata["video_size_bytes"] != video_path.stat().st_size:
        mismatches.append("size of the scene video differs")
    if not np.array_equal(
        frame_timestamps_ns, timestamps_from_video[: len(frame_timestamps_ns)]
    ):
        mismatches.append("frame timestamps differ from the .time file")
    if metadata["confidence_threshold"] != FACE_DETECTION_CONFIDENCE_THRESHOLD:
        mismatches.append(
            f"confidence threshold {metadata['confidence_threshold']} != "
            f"FACE_DETECTION_CONFIDENCE_THRESHOLD {FACE_DETECTION_CONFIDENCE_THRESHOLD}"
        )
    if metadata["inspireface_model_dir"] != str(INSPIREFACE_MODEL_DIR):
        mismatches.append("InspireFace model folder differs")
    if mismatches:
        raise ValueError(
            f"{cached_face_detections_file} does not match the current recording / settings, "
            "run the caching script again:\n - " + "\n - ".join(mismatches)
        )
