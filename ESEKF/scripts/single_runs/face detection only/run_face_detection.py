"""
Face detection on the Neon scene video of one recording, frame by frame with
FaceDetector (modules/detect_faces_from_frame.py: InspireFace dense landmarks + solvePnP
against the MediaPipe canonical face model)
-> position p and orientation q of every face in the camera frame (OpenCV: x right, y down,
z forward), one CSV row per face,
saved to out/intermediate tests/<recording name>/face_detections.csv

The original video is only read, never written.
"""

import time

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from esekf_config import (
    CALIBRATION_FILE_NAME,
    FACE_DETECTIONS_FILE_NAME,
    INTERMEDIATE_TESTS_DIR,
    RECORDINGS_DIR,
    SCENE_VIDEO_FILE_NAME,
    SCENE_VIDEO_TIMESTAMPS_FILE_NAME,
)
from modules.definitions.constants import check_neon_calibration
from modules.filter_runtime.detect_faces_from_frame import FaceDetector
from modules.filter_runtime.recording_selection import (
    find_recording_dirs,
    prompt_recording_selection,
    prompt_section_length,
    section_file_name,
)

CSV_HEADER = [
    "frame_index",
    "timestamp_ns",
    "face_index",
    # bounding box in pixels, only needed to place the text in the video
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "confidence",  # InspireFace detection confidence
    "px",
    "py",
    "pz",
    "qw",
    "qx",
    "qy",
    "qz",
]


def main():
    # find recordings with a scene video, ask user which one to use and how long the section should be
    recording_dirs = find_recording_dirs(RECORDINGS_DIR, SCENE_VIDEO_FILE_NAME)
    selected_recording_dir = prompt_recording_selection(recording_dirs)
    section_length_seconds = prompt_section_length()

    video_path = selected_recording_dir / SCENE_VIDEO_FILE_NAME
    frame_timestamps = np.fromfile(
        selected_recording_dir / SCENE_VIDEO_TIMESTAMPS_FILE_NAME, dtype="<i8"
    )

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(video_path)
    # how many frames will be processed, the section always starts at frame 0
    total_frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = total_frame_count
    if section_length_seconds is not None:
        section_end = frame_timestamps[0] + section_length_seconds * 1e9
        frames_in_section = int(np.count_nonzero(frame_timestamps <= section_end))
        frames_to_process = min(frames_in_section, total_frame_count)

    # timing (seconds), CSV writing is not measured
    frame_reading_times = []  # per frame: video.read
    detection_times = []  # per frame: InspireFace face_detection
    face_pose_times = []  # per face: landmarks + solvePnP + p/q

    try:
        check_neon_calibration(selected_recording_dir / CALIBRATION_FILE_NAME)
        with FaceDetector() as detector:
            progress_bar = tqdm(total=frames_to_process, unit=" frame")
            # one row per detected face, written to the CSV at the end
            face_rows = []

            frame_index = 0
            while frame_index < frames_to_process:
                frame_reading_start = time.perf_counter()
                frame_was_read, image = video.read()
                if not frame_was_read:
                    break
                frame_reading_times.append(time.perf_counter() - frame_reading_start)

                faces = detector.detect(image)
                detection_times.append(detector.last_detection_time)
                face_pose_times.extend(detector.last_face_pose_times)
                for _ in detector.last_failed_face_indices:
                    progress_bar.write(f"frame {frame_index}: solvePnP failed")

                # pose in the camera frame (OpenCV) -> one CSV row per face
                for face in faces:
                    face_rows.append(
                        [
                            frame_index,
                            frame_timestamps[frame_index],
                            face.face_index,
                            *face.box,
                            face.confidence,
                            *face.position,
                            *face.orientation,
                        ]
                    )

                frame_index += 1
                progress_bar.update(1)

            progress_bar.close()

        # write all collected faces at once, only after the whole section is processed
        output_csv_path = (
            INTERMEDIATE_TESTS_DIR
            / selected_recording_dir.name
            / section_file_name(FACE_DETECTIONS_FILE_NAME, section_length_seconds)
        )
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(face_rows, columns=CSV_HEADER).to_csv(output_csv_path, index=False)
        print(f"frames 0..{frame_index - 1} -> {output_csv_path}")
        print_timing_summary(frame_reading_times, detection_times, face_pose_times)

    finally:
        video.release()


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------


def print_timing_summary(frame_reading_times, detection_times, face_pose_times):
    number_of_frames = len(detection_times)
    if number_of_frames == 0:
        return
    number_of_faces = len(face_pose_times)

    reading_per_frame = sum(frame_reading_times) / number_of_frames
    detection_per_frame = sum(detection_times) / number_of_frames
    face_pose_per_face = sum(face_pose_times) / max(number_of_faces, 1)
    # frames without a face count too
    detection_and_pose_per_frame = (
        sum(detection_times) + sum(face_pose_times)
    ) / number_of_frames
    total_per_frame = reading_per_frame + detection_and_pose_per_frame

    print("\ntiming (without CSV writing):")
    print("---")
    print(
        f" reading frame (video.read):     {1000 * reading_per_frame:6.1f} ms per frame"
    )
    print(
        f" InspireFace detection:          {1000 * detection_per_frame:6.1f} ms per frame"
    )
    print(
        f" landmarks + solvePnP + p/q:     {1000 * face_pose_per_face:6.1f} ms per face"
    )
    print("---")
    print(
        f" -> reading frames included:     {1000 * total_per_frame:6.1f} ms per frame"
        f"   ({1 / total_per_frame:.0f} fps possible)"
    )
    print(
        f" -> detection + pose only:       {1000 * detection_and_pose_per_frame:6.1f} ms per frame"
        f"   ({1 / detection_and_pose_per_frame:.0f} fps possible)"
    )


if __name__ == "__main__":
    main()
