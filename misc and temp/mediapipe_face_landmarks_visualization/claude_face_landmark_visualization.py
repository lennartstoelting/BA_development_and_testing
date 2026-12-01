"""Interactive 3D view of MediaPipe's canonical face model (rotate with the mouse)."""

import matplotlib.pyplot as plt
import numpy as np

OBJ_PATH = "canonical_face_model.obj"  # from mediapipe/modules/face_geometry/data/
HIGHLIGHT = [
    46,
    300,
    33,
    263,
    168,  # nose_bridge
    4,  # nose_tip
    152,  # chin
    234,
    454,
]  # labelled in red
LABEL_ALL = False  # True = write the index next to every one of the 468 points

# Read the vertices: line "v x y z", index i = (i+1)-th "v" line
vertices = []
with open(OBJ_PATH) as obj_file:
    for line in obj_file:
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
vertices = np.array(
    vertices
)  # (468, 3), MediaPipe axes: x = face's left, y = up, z = forward, in cm

# Into our axes: x = face's right, y = forward, z = up (mm, origin = point 4)
points = 10 * np.column_stack(
    [-vertices[:, 0], vertices[:, 2] - vertices[4, 2], vertices[:, 1] - vertices[4, 1]]
)

figure = plt.figure()
axes = figure.add_subplot(projection="3d")
axes.scatter(points[:, 0], points[:, 1], points[:, 2], s=3, c="blue")
axes.scatter(*points[HIGHLIGHT].T, s=30, c="red")

label_indices = range(len(points)) if LABEL_ALL else HIGHLIGHT
for index in label_indices:
    axes.text(
        *points[index],
        str(index),
        fontsize=7,
        color="red" if index in HIGHLIGHT else "black"
    )

axes.set_xlabel("x (face's right) [mm]")
axes.set_ylabel("y (forward) [mm]")
axes.set_zlabel("z (up) [mm]")
axes.set_box_aspect(np.ptp(points, axis=0))  # equal scale on all axes
axes.view_init(elev=10, azim=90)  # start looking at the face from the front
plt.show()
