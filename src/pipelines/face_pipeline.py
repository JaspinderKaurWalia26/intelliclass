import dlib
import numpy as np
import face_recognition_models
import streamlit as st
from src.database.db import get_all_students
from src.utils.logger import setup_logger

logger = setup_logger("face_pipeline")

@st.cache_resource
def load_dlib_models():
    """Load and cache dlib models for face detection, landmark prediction, and recognition."""
    try:
        logger.info("Initializing and loading Dlib models (face detector, shape predictor, face recognizer)...")
        face_detector = dlib.get_frontal_face_detector()

        shape_predictor = dlib.shape_predictor(
            face_recognition_models.pose_predictor_model_location()
        )

        face_recognizer = dlib.face_recognition_model_v1(
            face_recognition_models.face_recognition_model_location()
        )

        logger.info("Dlib models successfully loaded.")
        return face_detector, shape_predictor, face_recognizer
    except Exception as e:
        logger.error(f"Failed to load Dlib models: {e}", exc_info=True)
        raise e


def get_face_embeddings(image_numpy):
    """Detect all faces in an image and return their 128-d embeddings."""
    try:
        logger.info("Extracting face embeddings from image...")
        face_detector, shape_predictor, face_recognizer = load_dlib_models()

        # Upsample once (second arg=1) to detect smaller/distant faces
        detected_faces = face_detector(image_numpy, 1)

        face_embeddings_list = []

        for face_rectangle in detected_faces:
            face_shape_landmark = shape_predictor(image_numpy, face_rectangle)

            # num_jitters=1: compute descriptor once (higher = more accurate but slower)
            face_descriptor_embedding = face_recognizer.compute_face_descriptor(image_numpy, face_shape_landmark, 1)
            face_embeddings_list.append(np.array(face_descriptor_embedding))

        logger.info(f"Extracted {len(face_embeddings_list)} face embedding(s) from image.")
        return face_embeddings_list
    except Exception as e:
        logger.error(f"Error extracting face embeddings: {e}", exc_info=True)
        return []


def get_trained_model():
    """Load all student embeddings from the database and return them as training data."""
    try:
        logger.info("Retrieving trained student embeddings from database...")
        known_face_embeddings_list = []
        known_student_ids_list = []

        all_students_records = get_all_students()

        if not all_students_records:
            logger.warning("No students found in the database. Cannot train classifier.")
            return None

        for student_record in all_students_records:
            student_face_embedding = student_record.get('face_embedding')

            # Skip students who have no stored face embedding
            if student_face_embedding:
                known_face_embeddings_list.append(np.array(student_face_embedding))
                known_student_ids_list.append(student_record.get('student_id'))

        if len(known_face_embeddings_list) == 0:
            logger.warning("No student face embeddings found in database. Cannot train classifier.")
            return None

        logger.info(f"Loaded training data: {len(known_face_embeddings_list)} embedding samples for {len(set(known_student_ids_list))} unique student(s).")

        # Returns parallel lists: X = embeddings, y = corresponding student IDs
        return {'X': known_face_embeddings_list, 'y': known_student_ids_list}
    except Exception as e:
        logger.error(f"Error building trained model: {e}", exc_info=True)
        return None


def train_classifier():
    """Force-refresh the face classifier by clearing Streamlit's resource cache and reloading embeddings."""
    logger.info("Retraining/refreshing face classifier cache...")
    st.cache_resource.clear()
    trained_model_data = get_trained_model()
    retraining_success_status = bool(trained_model_data)
    logger.info(f"Retraining completed. Success status: {retraining_success_status}")
    return retraining_success_status


def predict_attendance(classroom_image_numpy):
    """Match detected faces in a classroom image against known student embeddings and return attendance results."""
    try:
        logger.info("Predicting attendance from class image...")
        detected_face_embeddings = get_face_embeddings(classroom_image_numpy)
        detected_student_ids_map = {}
        unrecognized_faces_count = 0

        trained_model_data = get_trained_model()

        if not trained_model_data:
            logger.warning("No face training model data loaded. Prediction aborted.")
            return detected_student_ids_map, unrecognized_faces_count, len(detected_face_embeddings)

        if not detected_face_embeddings:
            logger.info("No face encodings detected in classroom image.")
            return detected_student_ids_map, unrecognized_faces_count, len(detected_face_embeddings)

        known_face_embeddings_list = trained_model_data['X']
        known_student_ids_list = trained_model_data['y']

        # Faces with distance above this threshold are treated as unrecognized
        resemblance_threshold = 0.50
        logger.info(f"Matching {len(detected_face_embeddings)} face(s) using resemblance threshold = {resemblance_threshold}")

        for face_index, encoding in enumerate(detected_face_embeddings):
            # Compute L2 (Euclidean) distance between detected face and every stored embedding
            euclidean_distances_list = [np.linalg.norm(encoding - train_emb) for train_emb in known_face_embeddings_list]

            if not euclidean_distances_list:
                unrecognized_faces_count += 1
                continue

            minimum_euclidean_distance = min(euclidean_distances_list)
            best_match_index = np.argmin(euclidean_distances_list)
            predicted_student_id = known_student_ids_list[best_match_index]

            if minimum_euclidean_distance <= resemblance_threshold:
                # Mark student as present; int() ensures consistent key type
                detected_student_ids_map[int(predicted_student_id)] = True
                logger.info(f"Face #{face_index+1}: Matched student ID {predicted_student_id} (distance={minimum_euclidean_distance:.4f})")
            else:
                unrecognized_faces_count += 1
                logger.info(f"Face #{face_index+1}: No match found (closest distance={minimum_euclidean_distance:.4f})")

        logger.info(f"Attendance prediction results: Detected {len(detected_student_ids_map)} unique student(s), {unrecognized_faces_count} unknown face(s).")
        return detected_student_ids_map, unrecognized_faces_count, len(detected_face_embeddings)
    except Exception as e:
        logger.error(f"Error predicting face attendance: {e}", exc_info=True)
        return {}, 0, 0