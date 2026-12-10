import dlib
import numpy as np
import face_recognition_models
import streamlit as st
from PIL import Image

from src.database.db import get_all_students


# Recognition settings
FACE_DISTANCE_THRESHOLD = 0.60
AMBIGUITY_MARGIN = 0.05
EMBEDDING_SIZE = 128

# Small in-plane rotations help the HOG detector find slightly tilted faces.
# These do not replace a true side-profile detector, so keep registration
# angles moderate (roughly 15-30 degrees left/right).
DETECTION_ROTATIONS = (0, -15, 15, -30, 30)


@st.cache_resource
def load_dlib_models():
    detector = dlib.get_frontal_face_detector()
    shape_predictor = dlib.shape_predictor(
        face_recognition_models.pose_predictor_model_location()
    )
    face_recognition_model = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )
    return detector, shape_predictor, face_recognition_model


def _detect_faces_with_rotation(image_np):
    """Find faces in the original image, then retry tilted views if needed.

    The HOG frontal detector is not a dedicated profile-face detector. Trying
    modest in-plane rotations helps with head tilt; asking users to turn only
    slightly left/right is still important.
    """
    detector, _, _ = load_dlib_models()
    image = Image.fromarray(np.asarray(image_np, dtype=np.uint8)).convert("RGB")

    # Try the original image first. Do not combine detections from rotated
    # copies, since those would count the same person more than once.
    for angle in DETECTION_ROTATIONS:
        candidate = np.asarray(
            image if angle == 0 else image.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=True
            )
        )
        # First try the normal scale, then a higher upsample for small faces.
        for upsample in (1, 2):
            rectangles, scores, _ = detector.run(candidate, upsample, 0)
            if rectangles:
                return candidate, rectangles, scores

    return np.asarray(image), [], []


def get_face_embeddings(image_np):
    """Return one 128D descriptor per face detected in an RGB image."""
    _, shape_predictor, face_recognition_model = load_dlib_models()

    image_for_detection, faces, _ = _detect_faces_with_rotation(image_np)
    encodings = []

    for face in faces:
        shape = shape_predictor(image_for_detection, face)
        descriptor = face_recognition_model.compute_face_descriptor(
            image_for_detection, shape, 1
        )
        encoding = np.asarray(descriptor, dtype=np.float64)

        if encoding.shape == (EMBEDDING_SIZE,) and np.all(np.isfinite(encoding)):
            encodings.append(encoding)

    return encodings


def normalize_embeddings(embedding_data):
    """Normalize either one stored 128D embedding or a list of embeddings.

    Supports legacy rows containing [128 values] and new rows containing
    [[128 values], [128 values], ...].
    """
    if embedding_data is None:
        return []

    try:
        array = np.asarray(embedding_data, dtype=np.float64)

        if array.ndim == 1:
            candidates = [array]
        elif array.ndim == 2:
            candidates = list(array)
        else:
            return []

        valid = []
        for candidate in candidates:
            candidate = np.asarray(candidate, dtype=np.float64)
            if (
                candidate.shape == (EMBEDDING_SIZE,)
                and np.all(np.isfinite(candidate))
            ):
                valid.append(candidate)

        return valid
    except (TypeError, ValueError):
        return []


def normalize_embedding(embedding):
    """Backward-compatible helper returning the first valid embedding."""
    embeddings = normalize_embeddings(embedding)
    return embeddings[0] if embeddings else None


@st.cache_resource
def get_trained_model():
    students = get_all_students() or []
    if not students:
        return None

    embeddings = []
    student_ids = []

    for student in students:
        student_id = student.get("student_id")
        stored_embedding = student.get("face_embedding")

        if student_id is None or stored_embedding is None:
            continue

        # IMPORTANT: retain every valid registered sample for this student.
        student_embeddings = normalize_embeddings(stored_embedding)
        for embedding in student_embeddings:
            embeddings.append(embedding)
            student_ids.append(student_id)

    if not embeddings:
        return None

    return {"X": embeddings, "y": student_ids}


def train_classifier():
    """Refresh stored student embeddings after registration."""
    get_trained_model.clear()
    return get_trained_model() is not None


def predict_attendance(class_image_np):
    encodings = get_face_embeddings(class_image_np)
    detected_student = {}

    model_data = get_trained_model()
    if model_data is None:
        return detected_student, [], len(encodings)

    known_embeddings = model_data["X"]
    known_student_ids = model_data["y"]
    all_students = list(dict.fromkeys(known_student_ids))

    for face_encoding in encodings:
        distances = []

        # Compare against every registered sample, not just the first sample.
        for known_embedding, student_id in zip(
            known_embeddings, known_student_ids
        ):
            distance = float(np.linalg.norm(known_embedding - face_encoding))
            distances.append((distance, student_id))

        if not distances:
            continue

        distances.sort(key=lambda item: item[0])
        best_distance, best_student_id = distances[0]

        if best_distance > FACE_DISTANCE_THRESHOLD:
            continue

        # Compare the best distance for each distinct student. Otherwise,
        # two close samples belonging to the same student can look ambiguous.
        best_per_student = {}
        for distance, student_id in distances:
            if (
                student_id not in best_per_student
                or distance < best_per_student[student_id]
            ):
                best_per_student[student_id] = distance

        ranked_students = sorted(
            (distance, student_id)
            for student_id, distance in best_per_student.items()
        )

        best_distance, best_student_id = ranked_students[0]
        if best_distance > FACE_DISTANCE_THRESHOLD:
            continue

        if (
            len(ranked_students) > 1
            and ranked_students[1][0] - best_distance < AMBIGUITY_MARGIN
        ):
            continue

        detected_student[best_student_id] = True

    return detected_student, all_students, len(encodings)
