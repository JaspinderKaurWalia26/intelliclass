from src.database.config import supabase
import bcrypt
from src.utils.logger import setup_logger

logger = setup_logger("database")


def hash_password(password: str) -> str:
    """Hash a plain text password using bcrypt."""
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def check_password(password: str, hashed_password: str) -> bool:
    """Verify a plain text password against its hashed version."""
    return bcrypt.checkpw(password.encode(), hashed_password.encode())


def check_teacher_exists(username: str) -> bool:
    """Check if a teacher exists in the database by their username."""
    try:
        logger.info(f"Checking if teacher exists: {username}")
        supabase_response = supabase.table("teachers").select("username").eq("username", username).execute()
        teacher_exists = len(supabase_response.data) > 0
        logger.info(f"Teacher exist check for '{username}': {teacher_exists}")
        return teacher_exists
    except Exception as e:
        logger.error(f"Error in check_teacher_exists for '{username}': {e}", exc_info=True)
        raise e


def create_teacher(username: str, password: str, name: str) -> list:
    """Create a new teacher profile in the database."""
    try:
        logger.info(f"Creating teacher account: {username} (Name: {name})")
        teacher_payload = {
            "username": username,
            "password": hash_password(password),  # Store only the hashed password, never plaintext
            "name": name
        }
        supabase_response = supabase.table("teachers").insert(teacher_payload).execute()
        logger.info(f"Successfully created teacher account: {username}")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Failed to create teacher '{username}': {e}", exc_info=True)
        raise e


def teacher_login(username: str, password: str) -> dict:
    """Verify teacher credentials and return their record if successful, or None on failure."""
    try:
        logger.info(f"Attempting teacher login for: {username}")
        supabase_response = supabase.table("teachers").select("*").eq("username", username).execute()
        if supabase_response.data:
            teacher_record = supabase_response.data[0]
            if check_password(password, teacher_record['password']):
                logger.info(f"Teacher login successful for: {username}")
                return teacher_record
        logger.warning(f"Teacher login failed (invalid username or password) for: {username}")
        return None
    except Exception as e:
        logger.error(f"Exception during teacher login for '{username}': {e}", exc_info=True)
        return None


def get_all_students() -> list:
    """Retrieve all student records from the database."""
    try:
        logger.info("Fetching all students from database")
        supabase_response = supabase.table('students').select("*").execute()
        logger.info(f"Successfully retrieved {len(supabase_response.data)} students")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Error retrieving all students: {e}", exc_info=True)
        return []


def create_student(new_name: str, face_embedding: list = None, voice_embedding: list = None) -> list:
    """Insert a new student profile with optional biometric embeddings into the database."""
    try:
        logger.info(f"Creating student record: '{new_name}' with embeddings: face={face_embedding is not None}, voice={voice_embedding is not None}")
        student_payload = {
            'name': new_name,
            'face_embedding': face_embedding,   # 128-d dlib face descriptor; None if not yet enrolled
            'voice_embedding': voice_embedding  # 256-d Resemblyzer speaker embedding; None if not yet enrolled
        }
        supabase_response = supabase.table('students').insert(student_payload).execute()
        logger.info(f"Successfully created student: '{new_name}'")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Failed to create student '{new_name}': {e}", exc_info=True)
        raise e


def create_subject(subject_code: str, name: str, section: str, teacher_id: int) -> list:
    """Create a new subject record in the database, linked to the owning teacher."""
    try:
        logger.info(f"Creating subject: {name} ({subject_code}), Section: {section} for Teacher ID: {teacher_id}")
        subject_payload = {
            "subject_code": subject_code,
            "name": name,
            "section": section,
            "teacher_id": teacher_id
        }
        supabase_response = supabase.table("subjects").insert(subject_payload).execute()
        logger.info(f"Successfully created subject: {name} ({subject_code})")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Failed to create subject '{subject_code}': {e}", exc_info=True)
        raise e


def get_teacher_subjects(teacher_id: int) -> list:
    """
    Retrieve all subjects for a teacher, augmented with total enrolled students
    and total unique class sessions derived from attendance log timestamps.
    """
    try:
        logger.info(f"Retrieving subjects for Teacher ID: {teacher_id}")
        supabase_response = supabase.table('subjects').select("*, subject_students(count), attendance_logs(timestamp)").eq("teacher_id", teacher_id).execute()
        subjects_list = supabase_response.data

        for subject in subjects_list:
            subject['total_students'] = subject.get("subject_students", [{}])[0].get('count', 0) if subject.get('subject_students') else 0

            # Count unique timestamps to get the number of distinct class sessions held
            attendance_records = subject.get('attendance_logs', [])
            unique_sessions = len(set(log['timestamp'] for log in attendance_records))
            subject['total_classes'] = unique_sessions

            # Remove raw nested data now that aggregates are computed
            subject.pop('subject_student', None)
            subject.pop('attendance_logs', None)

        logger.info(f"Retrieved {len(subjects_list)} subjects for Teacher ID: {teacher_id}")
        return subjects_list
    except Exception as e:
        logger.error(f"Error retrieving teacher subjects for {teacher_id}: {e}", exc_info=True)
        return []


def enroll_student_to_subject(student_id: int, subject_id: int) -> list:
    """Enroll a student in a subject by inserting a row into the subject_students join table."""
    try:
        logger.info(f"Enrolling Student ID: {student_id} to Subject ID: {subject_id}")
        enrollment_payload = {
            'student_id': student_id,
            "subject_id": subject_id
        }
        supabase_response = supabase.table('subject_students').insert(enrollment_payload).execute()
        logger.info(f"Successfully enrolled Student {student_id} to Subject {subject_id}")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Failed to enroll student {student_id} to subject {subject_id}: {e}", exc_info=True)
        raise e


def unenroll_student_from_subject(student_id: int, subject_id: int) -> list:
    """Remove a student's enrollment from a subject by deleting their join table row."""
    try:
        logger.info(f"Unenrolling Student ID: {student_id} from Subject ID: {subject_id}")
        supabase_response = supabase.table('subject_students').delete().eq('student_id', student_id).eq('subject_id', subject_id).execute()
        logger.info(f"Successfully unenrolled Student {student_id} from Subject {subject_id}")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Failed to unenroll student {student_id} from subject {subject_id}: {e}", exc_info=True)
        raise e


def get_student_subjects(student_id: int) -> list:
    """Get all subjects a student is currently enrolled in, with full subject details."""
    try:
        logger.info(f"Fetching subjects for Student ID: {student_id}")
        supabase_response = supabase.table('subject_students').select('*, subjects(*)').eq('student_id', student_id).execute()
        logger.info(f"Retrieved {len(supabase_response.data)} subjects for Student ID: {student_id}")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Error fetching student subjects for Student {student_id}: {e}", exc_info=True)
        return []


def get_student_attendance(student_id: int) -> list:
    """Get all attendance log rows for a student, joined with subject details."""
    try:
        logger.info(f"Fetching attendance logs for Student ID: {student_id}")
        supabase_response = supabase.table('attendance_logs').select('*, subjects(*)').eq('student_id', student_id).execute()
        logger.info(f"Retrieved {len(supabase_response.data)} attendance records for Student ID: {student_id}")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Error fetching student attendance for Student {student_id}: {e}", exc_info=True)
        return []


def create_attendance(logs: list) -> list:
    """Insert a batch of attendance log rows in a single database call."""
    try:
        logger.info(f"Inserting {len(logs)} attendance log records")
        supabase_response = supabase.table('attendance_logs').insert(logs).execute()
        logger.info(f"Successfully inserted {len(supabase_response.data)} attendance logs")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Failed to insert attendance logs: {e}", exc_info=True)
        raise e


def get_attendance_for_teacher(teacher_id: int) -> list:
    """Retrieve all attendance records for subjects owned by a specific teacher."""
    try:
        logger.info(f"Fetching attendance logs for Teacher ID: {teacher_id}")
        # Inner join on subjects ensures only this teacher's subjects are returned
        supabase_response = supabase.table('attendance_logs').select("*, subjects!inner(*), students(*)").eq('subjects.teacher_id', teacher_id).execute()
        logger.info(f"Successfully retrieved {len(supabase_response.data)} attendance logs for Teacher ID: {teacher_id}")
        return supabase_response.data
    except Exception as e:
        logger.error(f"Error fetching attendance for Teacher {teacher_id}: {e}", exc_info=True)
        return []


def get_subject_total_classes_map(subject_ids: list) -> dict:
    """
    Return a dict of {subject_id: total_unique_sessions} for the given subject IDs.
    Uniqueness is determined by distinct timestamps in the attendance logs.
    """
    if not subject_ids:
        return {}
    try:
        logger.info(f"Fetching total classes for Subject IDs: {subject_ids}")
        supabase_response = supabase.table('attendance_logs').select('subject_id, timestamp').in_('subject_id', subject_ids).execute()

        # Group timestamps into sets per subject to count unique sessions
        subject_classes_map = {}
        for row in supabase_response.data:
            sub_id = row['subject_id']
            ts = row['timestamp']
            if sub_id not in subject_classes_map:
                subject_classes_map[sub_id] = set()
            if ts:
                subject_classes_map[sub_id].add(ts)

        return {sub_id: len(ts_set) for sub_id, ts_set in subject_classes_map.items()}
    except Exception as e:
        logger.error(f"Error fetching total classes for subjects {subject_ids}: {e}", exc_info=True)
        return {}