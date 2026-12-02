"""Head turn measurement from the face detector's 5 landmarks.

The nose offset ratio is how far the nose tip sits from the midpoint between
the eyes, as a fraction of the distance between the eyes:

    ratio = (nose_x - eye_midpoint_x) / eye_distance

  - Facing the camera: about 0 (a real selfie measured +0.011).
  - Real head turned ~30 degrees: typically 0.25-0.5, because a face is 3-D and
    the nose sticks out of the plane of the eyes.
  - A flat photo tilted in front of the camera: stays near 0 (measured -0.004 to
    +0.084 for a printed selfie tilted 20-50 degrees in simulation), because
    every point of a flat picture is squeezed by the same perspective.

That difference is what lets a "turn your head" challenge tell a live face
from a photo held up to the camera.

Sign: positive means the nose moved towards the right of the image. In a
normal (non-mirrored) camera image that is the person turning to THEIR left.
"""

from __future__ import annotations

from app.services.face_match.engine import DetectedFace

# YuNet landmark layout in the raw row: x, y, w, h, then (x, y) for the
# person's right eye, left eye, nose tip, right mouth corner, left mouth corner.
_RIGHT_EYE_X, _LEFT_EYE_X, _NOSE_X = 4, 6, 8


def nose_offset_ratio(face: DetectedFace) -> float:
    r = face.raw
    right_eye_x, left_eye_x, nose_x = float(r[_RIGHT_EYE_X]), float(r[_LEFT_EYE_X]), float(r[_NOSE_X])
    eye_distance = abs(left_eye_x - right_eye_x)
    if eye_distance < 1:
        return 0.0
    return (nose_x - (right_eye_x + left_eye_x) / 2) / eye_distance
