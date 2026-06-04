import streamlit as st
from src.database.db import enroll_student_to_subject
from src.database.config import supabase
import time


@st.dialog("Quick Enrollment")
def auto_enroll_dialog(subject_code):
    # Retrieve the logged-in student's ID from session state
    student_id = st.session_state.student_data['student_id']

    # Query the subjects table to find a subject matching the provided join code
    subject_query_response = supabase.table('subjects').select('subject_id, name').eq('subject_code', subject_code).execute()
    if not subject_query_response.data:
        # If no subject matches the code, show an error and allow the user to close the dialog
        st.error('Subject Code not found!')
        if st.button('Close'):
            st.query_params.clear()
            st.rerun()
        return
    matched_subject_record = subject_query_response.data[0]

    # Check if the student is already enrolled in the matched subject
    existing_enrollment_check = supabase.table('subject_students').select('*').eq('subject_id', matched_subject_record['subject_id']).eq('student_id', student_id).execute()
    if existing_enrollment_check.data:
        # Notify the student and exit early if already enrolled
        st.info("You're already enrolled!")
        if st.button('Got it!'):
            st.query_params.clear()
            st.rerun()
        return

    # Prompt the student to confirm enrollment in the matched subject
    st.markdown(f'Would you like to enroll in **{matched_subject_record["name"]}**?')

    col_cancel_button, col_confirm_button = st.columns(2)

    # Cancel: clear the join code query param and dismiss the dialog
    with col_cancel_button:
        if st.button('No thanks'):
            st.query_params.clear()
            st.rerun()

    # Confirm: enroll the student, show success message, then rerun after a short delay
    with col_confirm_button:
        if st.button('Yes enroll now!', type='primary', width='stretch'):
            enroll_student_to_subject(student_id, matched_subject_record['subject_id'])
            st.success('Joined successfully!')
            st.query_params.clear()
            time.sleep(2)  # Brief pause to let the user see the success message before rerun
            st.rerun()