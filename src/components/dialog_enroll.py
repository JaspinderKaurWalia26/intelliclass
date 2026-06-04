import streamlit as st
from src.database.db import enroll_student_to_subject
from src.database.config import supabase
import time


@st.dialog("Enroll in Subject")
def enroll_dialog():
    st.write('Enter the subject code provided by your teacher to enroll')

    # Input field for the subject join code provided by the teacher
    join_code = st.text_input('Subject Code', placeholder='Eg. CS101')

    if st.button('Enroll now', type='primary', width='stretch'):
        if join_code:
            # Query the subjects table to find a subject matching the entered code
            subject_query_response = supabase.table('subjects').select('subject_id, name, subject_code').eq('subject_code', join_code).execute()
            if subject_query_response.data:
                matched_subject_record = subject_query_response.data[0]

                # Retrieve the logged-in student's ID from session state
                student_id = st.session_state.student_data['student_id']

                # Check if the student is already enrolled in the matched subject
                existing_enrollment_check = supabase.table('subject_students').select('*').eq('subject_id', matched_subject_record['subject_id']).eq('student_id', student_id).execute()
                if existing_enrollment_check.data:
                    # Warn if the student is already enrolled
                    st.warning('You are already enrolled in this program')
                else:
                    # Enroll the student and rerun after a short delay to reflect changes
                    enroll_student_to_subject(student_id, matched_subject_record['subject_id'])
                    st.success('Successfully enrolled!')
                    time.sleep(1)  # Brief pause to let the user see the success message before rerun
                    st.rerun()
        else:
            # Warn the user if the subject code field is left empty
            st.warning('Please enter a subject code')