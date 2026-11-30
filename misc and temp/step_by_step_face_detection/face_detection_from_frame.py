import cv2
import inspireface as isf
import os
import numpy as np
from scipy.spatial.transform import Rotation

MEDIAPIPE_OBJ_PATH = "canonical_face_model_modified.obj"
IMAGE_DIR = "../neon_first_frame.jpg"

# [InspireFace index (2D image), MediaPipe index (3D model)]
LANDMARK_INDICES = np.array(
    [
        [100, 4],  # nose_tip
        [101, 168],  # nose_bridge
        [51, 33],  # right_eye_outer
        [59, 263],  # left_eye_outer
        [33, 46],  # right_eyebrow_outer
        [42, 276],  # left_eyebrow_outer
        [32, 234],  # right_jaw_top
        [0, 454],  # left_jaw_top
        [16, 152],  # chin
    ]
)

# Camera matrix (ensure you replace with your camera's calibration data)
# Neon scene camera calibration (calibration.bin, recording 2026-11-24-12-08-11)
CAMERA_MATRIX = np.array(
    [
        [885.3211752603, 0, 820.2907996996],
        [0, 885.020833382, 582.9578420066],
        [0, 0, 1],
    ],
    dtype=float,
)

DISTORTION_COEFFS = np.array(
    [
        -0.1285128431,
        0.1088822906,
        -0.000392927,
        -0.0006529434,
        -0.0026668176,
        0.1625677794,
        0.0599612439,
        0.0188222727,
    ]
)


# OpenCV camera frame (x right, y down, z forward) -> our camera frame C (x right, y forward, z up)
C_FROM_OPENCV = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
# Orientation of a face looking straight back into the camera, expressed in C (= Rz(180°))
FACING_CAMERA = np.diag([-1.0, -1.0, 1.0])


def main():
    face_model_points = load_landmark_vertices()
    mediapipe_3D_object_points = np.array(face_model_points[LANDMARK_INDICES[:, 1]])

    image = cv2.imread(IMAGE_DIR)
    if image is None:
        raise FileNotFoundError(IMAGE_DIR)

    isf.set_logging_level(isf.HF_LOG_ERROR)
    isf.launch(
        resource_path=os.path.expanduser(
            "~/.inspireface/ms/models/tunmxy--InspireFace/snapshots/master/Pikachu"
        )
    )
    session = None
    try:
        session = isf.InspireFaceSession(
            isf.HF_ENABLE_FACE_POSE,
            isf.HF_DETECT_MODE_ALWAYS_DETECT,
            max_detect_num=10,
            detect_pixel_level=320,
        )
        faces = session.face_detection(image)
        # print_inspireface_output(faces)

        # for solvePnP, same 3D coords for all faces
        for face in faces:
            # solvePnP
            dense_points = session.get_face_dense_landmark(face)

            inspire_face_2D_image_points = np.array(
                dense_points[LANDMARK_INDICES[:, 0]]
            )
            success, rotation_vector, translation_vector = cv2.solvePnP(
                mediapipe_3D_object_points,
                inspire_face_2D_image_points,
                CAMERA_MATRIX,
                DISTORTION_COEFFS,
                flags=cv2.SOLVEPNP_SQPNP,
            )
            # Check if solvePnP was successful
            if not success:
                print("solvePnP failed to find a solution.")
                continue

            # output/drawings

            # print("Rotation Vector:\n", rotation_vector)
            # print("Translation Vector:\n", translation_vector)

            # draw_inspire_bounding_box(image, face)
            # draw_inspire_landmarks(image, dense_points)
            # draw_mediapipe_landmarks(
            #     image, face_model_points, rotation_vector, translation_vector
            # )
            draw_solvePnP_axes(image, rotation_vector, translation_vector)
            # draw_inspireface_axes(image, face, translation_vector)
            draw_solvePnP_info(image, face, rotation_vector, translation_vector)

        if not cv2.imwrite("detected.jpg", image):
            raise RuntimeError("Could not write detected.jpg")

    finally:
        if session is not None:
            session.release()
        isf.terminate()


def load_landmark_vertices() -> np.ndarray:
    mediapipe_vertices = []
    with open(MEDIAPIPE_OBJ_PATH) as obj_file:
        for line in obj_file:
            # example of one vertex line: v 3.208229 3.223926 4.115822
            if not line.startswith("v "):
                continue
            coords = [float(value) for value in line.split()[1:4]]
            mediapipe_vertices.append(coords)
    mediapipe_vertices = np.array(mediapipe_vertices)

    # MediaPipe canonical face model (468 points): x = face's left, y = up, z = forward, unit is cm
    # My application: x = face's right, y = forward, z = up, unit is m)
    # also move all points over so (0,0,0) is on the nose tip
    nose_tip = mediapipe_vertices[LANDMARK_INDICES[0][1]]
    face_model_points = 0.01 * np.column_stack(
        [
            -(mediapipe_vertices[:, 0] - nose_tip[0]),
            mediapipe_vertices[:, 2] - nose_tip[2],
            mediapipe_vertices[:, 1] - nose_tip[1],
        ]
    )
    return face_model_points


def print_inspireface_output(faces):
    print(f"\n{len(faces)} faces detected:")

    for i, face in enumerate(faces):
        print(f"\nface nr. {i}:\n")
        print(f" location: {face.location}")
        print(f" pose:\n  roll={face.roll},\n  pitch={face.pitch},\n  yaw={face.yaw} ")


# ---------------------------------------------------------------------------
# draw calculated poses on output image
# ---------------------------------------------------------------------------


def draw_inspire_landmarks(image, dense_points):
    for index, landmark in enumerate(dense_points):
        cv2.circle(
            image,
            center=(int(landmark[0]), int(landmark[1])),
            radius=1,
            color=(255, 255, 0),
            thickness=2,
        )
        if index in (100, 16, 51, 59, 105, 104):
            cv2.putText(
                image,
                f"{index}",
                (int(landmark[0]), int(landmark[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )


def draw_mediapipe_landmarks(
    image, face_model_points, rotation_vector, translation_vector
):
    # Draw the whole MediaPipe face model with the found pose (magenta dots)
    model_points_image, _ = cv2.projectPoints(
        face_model_points,
        rotation_vector,
        translation_vector,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    for point in model_points_image.reshape(-1, 2).astype(int).tolist():
        cv2.circle(image, tuple(point), 1, (255, 0, 255), -1)


def draw_inspire_bounding_box(image, face):
    x1, y1, x2, y2 = face.location
    cv2.rectangle(image, (x1, y1), (x2, y2), (60, 170, 80), 2)


def draw_solvePnP_axes(image, rotation_vector, translation_vector):
    axis_length = 0.05  # metres
    axis_points_model = np.array(
        [
            [0, 0, 0],
            [axis_length, 0, 0],
            [0, axis_length, 0],
            [0, 0, axis_length],
        ],
        dtype=float,
    )
    # projectPoints does R·X + t, the distortion and the projection with K
    axis_points_image, _ = cv2.projectPoints(
        axis_points_model,
        rotation_vector,
        translation_vector,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    axis_points_image = axis_points_image.reshape(-1, 2).astype(int).tolist()
    origin = tuple(axis_points_image[0])
    cv2.line(image, origin, tuple(axis_points_image[1]), (0, 0, 255), 3)
    cv2.line(image, origin, tuple(axis_points_image[2]), (0, 255, 0), 3)
    cv2.line(image, origin, tuple(axis_points_image[3]), (255, 0, 0), 3)


def draw_inspireface_axes(image, face, translation_vector):
    # SDK angles relative to "looking straight back along the camera->face line of sight"
    # relative_rotation = Rz(yaw) · Rx(pitch) · Ry(roll)
    relative_rotation = Rotation.from_euler(
        "ZXY", [face.yaw, face.pitch, face.roll], degrees=True
    ).as_matrix()

    # The SDK gives no position, so the axes sit on the solvePnP nose tip
    nose_tip_position = C_FROM_OPENCV @ translation_vector.ravel()
    azimuth = np.arctan2(nose_tip_position[0], nose_tip_position[1])
    elevation = np.arctan2(
        nose_tip_position[2], np.hypot(nose_tip_position[0], nose_tip_position[1])
    )
    facing_line_of_sight = (
        Rotation.from_euler("ZX", [-azimuth, elevation]).as_matrix() @ FACING_CAMERA
    )
    rotation_camera_from_face = facing_line_of_sight @ relative_rotation
    rotation_vector, _ = cv2.Rodrigues(C_FROM_OPENCV.T @ rotation_camera_from_face)

    axis_length = 0.05  # metres
    axis_points_model = np.array(
        [
            [0, 0, 0],
            [axis_length, 0, 0],
            [0, axis_length, 0],
            [0, 0, axis_length],
        ],
        dtype=float,
    )
    axis_points_image, _ = cv2.projectPoints(
        axis_points_model,
        rotation_vector,
        translation_vector,
        CAMERA_MATRIX,
        DISTORTION_COEFFS,
    )
    axis_points_image = axis_points_image.reshape(-1, 2).astype(int).tolist()
    origin = tuple(axis_points_image[0])
    # thin, light colours to tell them apart from the solvePnP axes
    cv2.line(image, origin, tuple(axis_points_image[1]), (128, 128, 255), 3)
    cv2.line(image, origin, tuple(axis_points_image[2]), (128, 255, 128), 3)
    cv2.line(image, origin, tuple(axis_points_image[3]), (255, 128, 128), 3)


def draw_solvePnP_info(image, face, rotation_vector, translation_vector):
    x1, y1, x2, y2 = face.location

    # Pose in our camera frame C
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    rotation_camera_from_face = C_FROM_OPENCV @ rotation_matrix
    nose_tip_position = C_FROM_OPENCV @ translation_vector.ravel()  # metres
    distance = np.linalg.norm(nose_tip_position)

    # Angles relative to "looking straight into the camera":
    # relative_rotation = Rz(yaw) · Rx(pitch) · Ry(roll)
    relative_rotation = FACING_CAMERA.T @ rotation_camera_from_face
    pitch = np.degrees(np.arcsin(np.clip(relative_rotation[2, 1], -1, 1)))
    yaw = np.degrees(np.arctan2(-relative_rotation[0, 1], relative_rotation[1, 1]))
    roll = np.degrees(np.arctan2(-relative_rotation[2, 0], relative_rotation[2, 2]))

    text_lines = [
        f"p = ({nose_tip_position[0]:.2f}, {nose_tip_position[1]:.2f}, {nose_tip_position[2]:.2f}) m",
        f"d = {distance:.2f} m",
        f"yaw {yaw:.0f}  pitch {pitch:.0f}  roll {roll:.0f} deg",
    ]
    for line_number, text in enumerate(text_lines):
        cv2.putText(
            image,
            text,
            (x1, y2 + 25 + 25 * line_number),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )


if __name__ == "__main__":
    main()
