import streamlit as st
from src.pipelines.voice_pipeline import process_bulk_audio
from src.database.config import supabase
import pandas as pd
from src.components.dialog_attendance_results import show_attendance_result
from datetime import datetime

@st.dialog('Voice Attendance')
def voice_attendance_dialog(selected_subject_id):
    st.write('Record audio of students saying I am present. Then AI will recognize the students')

    # Audio input widget for recording classroom audio
    audio_data = st.audio_input("Record classroom audio")

    if st.button('Analyze Audio', width='stretch', type='primary'):
        if audio_data is None:
            st.error("Please record some audio first!")
            return

        with st.spinner('Processing Audio data'):
            # Fetch all students enrolled in the selected subject along with their details
            enrolled_students_response = supabase.table('subject_students').select("*, students(*)").eq('subject_id', selected_subject_id).execute()
            enrolled_students_list = enrolled_students_response.data

            if not enrolled_students_list:
                st.warning('No students enrolled in this course')
                return
            
            # Build a dict of student_id to voice_embedding for students who have a voice profile
            candidates_dict = {
                student_subject_node['students']['student_id']: student_subject_node['students']['voice_embedding'] 
                for student_subject_node in enrolled_students_list if student_subject_node['students'].get('voice_embedding')
            }

            if not candidates_dict:
                st.error('No enrolled students have voice profiles registered')
                return
            
            # Read raw audio bytes and run voice recognition pipeline against candidate profiles
            audio_bytes = audio_data.read()
            detected_speaker_scores_map = process_bulk_audio(audio_bytes, candidates_dict)

            results_list = []
            attendance_records_to_insert = []
            current_timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

            # Build attendance results and database records for each enrolled student
            for student_subject_node in enrolled_students_list:
                student_record = student_subject_node['students']

                # Get the recognition confidence score; default to 0.0 if not detected
                score = detected_speaker_scores_map.get(student_record['student_id'], 0.0)
                is_student_present = bool(score > 0)

                # Append display row for the results dataframe
                results_list.append({
                    "Name": student_record['name'],
                    "ID": student_record['student_id'],
                    "Source": f"{score:.4f}" if is_student_present else "-",
                    "Status": "✅ Present" if is_student_present else "❌ Absent"
                })

                # Append attendance log record for database insertion
                attendance_records_to_insert.append({
                    'student_id': student_record['student_id'],
                    'subject_id': selected_subject_id,
                    'timestamp': current_timestamp,
                    'is_present': bool(is_student_present)
                })
            
            # Store results in session state to persist across reruns
            st.session_state.voice_attendance_results = (pd.DataFrame(results_list), attendance_records_to_insert)

    # If results are available in session state, display the attendance review UI
    if st.session_state.get('voice_attendance_results'):
        st.divider()
        results_dataframe, logs = st.session_state.voice_attendance_results
        show_attendance_result(results_dataframe, logs)