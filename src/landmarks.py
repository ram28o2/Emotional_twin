"""
MediaPipe Holistic landmark extraction + normalization.

Replicates the feature layer of Subramanian et al. (2022), "Digital Twin Model:
A Real-Time Emotion Recognition System for Personalized Healthcare", IEEE Access 10.

The paper flattens 543 raw MediaPipe landmarks straight into a CSV:
    pose  33 x (x,y,z,visibility) = 132
    face 468 x (x,y,z)           = 1404
    hands 21 x (x,y,z) x 2       = 126
                                 -----
                                   1662 features

Those coordinates are normalized to the *image frame*, so they encode where the
subject sits in shot and how far they are from the camera. Move the chair and
every feature shifts. `extract(..., normalize=True)` re-expresses them in a
body-centred frame instead; `normalize=False` reproduces the paper verbatim so
the two can be compared head-to-head.
"""

from __future__ import annotations

import numpy as np

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - surfaced at import time
    raise ImportError(
        "mediapipe is required. Install with: pip install mediapipe opencv-python"
    ) from exc


N_POSE, N_FACE, N_HAND = 33, 468, 21
POSE_DIM, FACE_DIM, HAND_DIM = N_POSE * 4, N_FACE * 3, N_HAND * 3
FEATURE_DIM = POSE_DIM + FACE_DIM + HAND_DIM * 2  # 1662

# Pose landmark indices we anchor the body frame to.
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24

# Face landmark indices we anchor the face frame to.
NOSE_TIP = 1
L_EYE_OUTER, R_EYE_OUTER = 263, 33

_EPS = 1e-6


def build_feature_names() -> list[str]:
    """Column names matching the flattened feature vector, in order."""
    names: list[str] = []
    for i in range(N_POSE):
        names += [f"pose{i}_{c}" for c in ("x", "y", "z", "v")]
    for i in range(N_FACE):
        names += [f"face{i}_{c}" for c in ("x", "y", "z")]
    for hand in ("lh", "rh"):
        for i in range(N_HAND):
            names += [f"{hand}{i}_{c}" for c in ("x", "y", "z")]
    return names


# Slice boundaries into the flat vector, for the group-ablation study.
FEATURE_GROUPS = {
    "pose": (0, POSE_DIM),
    "face": (POSE_DIM, POSE_DIM + FACE_DIM),
    "hands": (POSE_DIM + FACE_DIM, FEATURE_DIM),
}


def new_holistic(static: bool = False, complexity: int = 1):
    """Create a Holistic solution. Caller is responsible for closing it."""
    return mp.solutions.holistic.Holistic(
        static_image_mode=static,
        model_complexity=complexity,
        smooth_landmarks=not static,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _pose_array(landmarks) -> np.ndarray:
    """(33, 4) array of x,y,z,visibility. Zeros if the pose was not detected."""
    if landmarks is None:
        return np.zeros((N_POSE, 4), dtype=np.float32)
    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks.landmark],
        dtype=np.float32,
    )


def _xyz_array(landmarks, n: int) -> np.ndarray:
    """(n, 3) array of x,y,z. Zeros if that body part was not detected."""
    if landmarks is None:
        return np.zeros((n, 3), dtype=np.float32)
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks.landmark], dtype=np.float32
    )


def _body_frame(pose: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Derive a person-centred coordinate frame from the pose landmarks.

    Returns (origin, scale, rotation) where origin is the mid-hip point, scale is
    the shoulder width, and rotation is the 2x2 matrix that levels the shoulder
    line. Falls back to a no-op frame when the pose is missing or degenerate,
    which keeps hand/face normalization working on face-only footage.
    """
    visible = pose[:, 3] > 0.5
    identity = np.eye(2, dtype=np.float32)

    if not (visible[L_HIP] and visible[R_HIP] and visible[L_SHOULDER] and visible[R_SHOULDER]):
        return np.zeros(3, dtype=np.float32), 1.0, identity

    mid_hip = (pose[L_HIP, :3] + pose[R_HIP, :3]) / 2.0
    shoulder_vec = pose[L_SHOULDER, :2] - pose[R_SHOULDER, :2]
    scale = float(np.linalg.norm(shoulder_vec))
    if scale < _EPS:
        return mid_hip, 1.0, identity

    # Rotate so the shoulder line lies flat, cancelling camera/body roll.
    cos_t, sin_t = shoulder_vec / scale
    rotation = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float32)
    return mid_hip, scale, rotation


def _apply_frame(pts: np.ndarray, origin: np.ndarray, scale: float, rot: np.ndarray) -> np.ndarray:
    """Translate to origin, level by rot, divide by scale. Leaves zeros untouched."""
    out = pts.copy()
    present = np.any(pts != 0.0, axis=1)
    if not np.any(present):
        return out
    centred = pts[present] - origin
    centred[:, :2] = centred[:, :2] @ rot.T
    out[present] = centred / scale
    return out


def _normalize_face(face: np.ndarray) -> np.ndarray:
    """
    Put the face in its own local frame: nose at the origin, inter-ocular
    distance as the unit. Facial *expression* is what we want to classify, and
    it should not depend on head position in shot or distance from the camera.
    """
    if not np.any(face):
        return face

    origin = face[NOSE_TIP].copy()
    eye_vec = face[L_EYE_OUTER, :2] - face[R_EYE_OUTER, :2]
    scale = float(np.linalg.norm(eye_vec))
    if scale < _EPS:
        return face - origin

    cos_t, sin_t = eye_vec / scale
    rotation = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float32)
    return _apply_frame(face, origin, scale, rotation)


def extract(results, normalize: bool = True) -> np.ndarray:
    """
    Flatten one Holistic result into a (1662,) float32 vector.

    normalize=False -> raw image coordinates, exactly as the paper uses them.
    normalize=True  -> pose and hands in a mid-hip/shoulder-width body frame,
                       face in a nose/inter-ocular face frame.

    Undetected body parts contribute zeros, so the vector length is constant.
    """
    pose = _pose_array(results.pose_landmarks)
    face = _xyz_array(results.face_landmarks, N_FACE)
    lh = _xyz_array(results.left_hand_landmarks, N_HAND)
    rh = _xyz_array(results.right_hand_landmarks, N_HAND)

    if normalize:
        origin, scale, rot = _body_frame(pose)
        pose_xyz = _apply_frame(pose[:, :3], origin, scale, rot)
        pose = np.hstack([pose_xyz, pose[:, 3:4]])  # visibility is already scale-free
        lh = _apply_frame(lh, origin, scale, rot)
        rh = _apply_frame(rh, origin, scale, rot)
        face = _normalize_face(face)

    return np.concatenate(
        [pose.ravel(), face.ravel(), lh.ravel(), rh.ravel()]
    ).astype(np.float32)


def detected_parts(results) -> dict[str, bool]:
    """Which parts MediaPipe actually found — used to drop empty frames."""
    return {
        "pose": results.pose_landmarks is not None,
        "face": results.face_landmarks is not None,
        "left_hand": results.left_hand_landmarks is not None,
        "right_hand": results.right_hand_landmarks is not None,
    }
