import os
import warnings
import logging
from src.utils.logger import setup_logger

# Setup app-level logger for tracking application lifecycle and navigation events
logger = setup_logger("app")
logger.info("IntelliClass App initialization started...")

# Suppress Python warnings and third-party verbose logs globally to keep console output clean
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Prevents tokenizer parallelism warnings in forked processes

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)       # Silence HuggingFace Transformers logs
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)  # Silence SentenceTransformers logs
logging.getLogger("chromadb").setLevel(logging.ERROR)           # Silence ChromaDB logs

import streamlit as st

from src.screens.home_screen import home_screen
from src.screens.teacher_screen import teacher_screen
from src.screens.student_screen import student_screen
from src.components.dialog_auto_enroll import auto_enroll_dialog

def main():
    # Configure Streamlit page metadata
    st.set_page_config(
        page_title='IntelliClass - AI Powered Attendance System',
        page_icon= "logo.png"
    )

    # Initialize login_type in session state if not already set
    if 'login_type' not in st.session_state:
        st.session_state['login_type'] = None

    # Route to the appropriate screen based on the current login type
    match st.session_state['login_type']:
        case 'teacher':
            logger.info("Navigating to Teacher Screen")
            teacher_screen()

        case 'student':
            logger.info("Navigating to Student Screen")
            student_screen()
        
        case None:
            logger.info("Navigating to Home Screen")
            home_screen()
    
    # Check for a join-code query parameter in the URL (used for class enrollment via shared link)
    join_code=st.query_params.get('join-code')
    if join_code:
        logger.info(f"Join code query parameter detected: {join_code}")

        # If the current user is not a student, switch login type to student and rerun to re-route
        if st.session_state.login_type!='student':
            logger.info("Switching login type to student to process join code")
            st.session_state.login_type='student'
            st.rerun()

        # Trigger auto-enroll dialog only if the user is logged in as a student
        if st.session_state.get('is_logged_in') and st.session_state.get('user_role')=='student':
            logger.info(f"Triggering auto-enroll dialog for join code: {join_code}")
            auto_enroll_dialog(join_code)


# Entry point: run the main application
main()