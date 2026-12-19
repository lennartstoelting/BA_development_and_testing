"""
summary:
runs the InspireFace face detection over every frame of all four whole recordings (one process
per recording) and caches everything InspireFace returns, so the batch filter runs can skip the
detection, no prompts, ideally this only has to run once

long version

The detection only depends on the video, the model and the session parameters, for the same
recording it always returns exactly the same results (tested 2026-12-16: bit-identical landmarks,
boxes and confidences across processes and frame orders). The cache therefore changes nothing in
the filter results, it only makes the batch runs faster.
Runtime measurements still have to use the full pipeline (batch_run_filter.py).

Only self.session of FaceDetector (modules/filter_runtime/detect_faces_from_frame.py) is used:
face_detection(image) per frame and get_face_dense_landmark(face) per face.
solvePnP is not cached, the filter run still computes it from the cached landmarks.

Writes out/cached_face_detections/<recording name>.npz, a .npz is an archive of numpy arrays,
read it with np.load(file), every array by its name:

    per frame (length N = number of frames in the video):
        frame_timestamps_ns     int64, from the .time file of the scene video
        faces_per_frame         int32, n_i, 0 = no face in this frame
    per face (length M = sum of all n_i), in frame order:
        boxes                   int32 (M, 4), x1, y1, x2, y2 in pixels (FaceInformation.location)
        confidences             float64 (M), FaceInformation.detection_confidence
        angles_deg              float64 (M, 3), roll, yaw, pitch of the InspireFace pose head
        dense_landmarks         float32 (M, 106, 2), get_face_dense_landmark, float32 is lossless
    metadata                    one JSON string: model, InspireFace version, session parameters,
                                confidence threshold, video size, sha256, date

The faces of frame i are the rows s_i ... s_i + n_i - 1 with s_i = n_0 + ... + n_(i-1)
(np.cumsum(faces_per_frame) - faces_per_frame).

The original recordings are only read. Each file is first written as <name>.npz.partial and only
renamed at the end, so an aborted run never leaves a half written cache behind.
"""

import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import cv2
import inspireface as isf
import numpy as np
from tqdm import tqdm

from esekf_config import (
    CALIBRATION_FILE_NAME,
    INSPIREFACE_MODEL_DIR,
    OUTPUT_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import (
    FACE_DETECTION_CONFIDENCE_THRESHOLD,
    check_neon_calibration,
)
from modules.filter_runtime.detect_faces_from_frame import FaceDetector
from modules.filter_runtime.recording_selection import (
    CONSOLE_DIVIDER,
    find_recording_dirs,
)

# could move to esekf_config.py once the filter run reads the cache as well
CACHED_FACE_DETECTIONS_DIR = OUTPUT_DIR / "cached_face_detections"

# only documented in the metadata, they are set in FaceDetector.__init__,
# if they change there, change them here too
MAX_DETECT_NUM = 10
DETECT_PIXEL_LEVEL = 320

VIDEO_HASH_CHUNK_BYTES = 64 * 1024 * 1024


def main():
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, SCENE_VIDEO_FILE_NAME)
    CACHED_FACE_DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"detecting the faces of {len(recording_dirs)} whole recordings in parallel...\n"
    )
    with ProcessPoolExecutor(max_workers=len(recording_dirs)) as executor:
        running_recordings = [
            executor.submit(
                detect_and_cache_faces_of_recording,
                recording_dir,
                CACHED_FACE_DETECTIONS_DIR / f"{recording_dir.name}.npz",
                progress_bar_position,
            )
            for progress_bar_position, recording_dir in enumerate(recording_dirs)
        ]
        # same order as recording_dirs, raises the error of a process here, if one failed
        summaries = [running.result() for running in running_recordings]

    print(CONSOLE_DIVIDER)
    for summary in summaries:
        print(summary)

    # desktop notification, so the end of the run is noticed without watching the console
    subprocess.run(
        ["notify-send", "batch_detect_and_cache_faces_of_all_recordings", "done"]
    )


# ---------------------------------------------------------------------------
# one recording (runs in its own process)
# ---------------------------------------------------------------------------


def detect_and_cache_faces_of_recording(recording_dir, cache_file, progress_bar_position):
    """detects the faces in every frame of one recording and saves them to cache_file, returns a summary line"""
    video_path = recording_dir / SCENE_VIDEO_FILE_NAME
    check_neon_calibration(recording_dir / CALIBRATION_FILE_NAME)
    frame_timestamps = np.fromfile(
        recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    video_frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    faces_per_frame = []
    boxes = []
    confidences = []
    angles_deg = []
    dense_landmarks = []

    progress_bar = tqdm(
        total=min(video_frame_count, len(frame_timestamps)),
        unit=" frame",
        desc=recording_dir.name,
        position=progress_bar_position,
    )
    try:
        with FaceDetector() as detector:
            # one frame per timestamp, the loop stops at whichever runs out first
            while len(faces_per_frame) < len(frame_timestamps):
                frame_was_read, image = video.read()
                if not frame_was_read:
                    break

                inspire_faces = detector.session.face_detection(image)
                faces_per_frame.append(len(inspire_faces))
                for face in inspire_faces:
                    boxes.append(face.location)
                    confidences.append(face.detection_confidence)
                    angles_deg.append((face.roll, face.yaw, face.pitch))
                    dense_landmarks.append(detector.session.get_face_dense_landmark(face))
                progress_bar.update(1)
    finally:
        progress_bar.close()
        video.release()

    frame_count = len(faces_per_frame)
    face_count = sum(faces_per_frame)
    metadata = {
        "recording": recording_dir.name,
        "inspireface_model_dir": str(INSPIREFACE_MODEL_DIR),
        "inspireface_version": isf.version(),
        "detect_mode": "HF_DETECT_MODE_ALWAYS_DETECT",
        "max_detect_num": MAX_DETECT_NUM,
        "detect_pixel_level": DETECT_PIXEL_LEVEL,
        "confidence_threshold": FACE_DETECTION_CONFIDENCE_THRESHOLD,
        "video_file": SCENE_VIDEO_FILE_NAME,
        "video_size_bytes": video_path.stat().st_size,
        "video_sha256": sha256_of_file(video_path),
        "video_frame_count_from_header": video_frame_count,
        "timestamp_count": len(frame_timestamps),
        "frames_cached": frame_count,
        "faces_cached": face_count,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    # written under a temporary name first, renamed only when complete
    partial_file = cache_file.with_name(cache_file.name + ".partial")
    with open(partial_file, "wb") as file:
        np.savez(
            file,
            frame_timestamps_ns=frame_timestamps[:frame_count].astype(np.int64),
            faces_per_frame=np.array(faces_per_frame, dtype=np.int32),
            boxes=np.array(boxes, dtype=np.int32).reshape(-1, 4),
            confidences=np.array(confidences, dtype=np.float64),
            angles_deg=np.array(angles_deg, dtype=np.float64).reshape(-1, 3),
            dense_landmarks=np.array(dense_landmarks, dtype=np.float32).reshape(
                -1, 106, 2
            ),
            metadata=np.array(json.dumps(metadata, indent=2)),
        )
    partial_file.replace(cache_file)

    return (
        f" > {cache_file.name}: {frame_count} frames, {face_count} faces, "
        f"{faces_per_frame.count(0)} frames without a face"
    )


def sha256_of_file(path):
    """checksum of the video, read in chunks so the whole file is never in memory"""
    file_hash = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(VIDEO_HASH_CHUNK_BYTES):
            file_hash.update(chunk)
    return file_hash.hexdigest()


if __name__ == "__main__":
    main()
