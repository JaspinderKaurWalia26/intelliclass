import streamlit as st
from PIL import Image
import numpy as np
import time
import os

from src.ui.base_layout import style_background_dashboard, style_base_layout
from src.components.header import header_dashboard
from src.components.footer import footer_dashboard
from src.pipelines.face_pipeline import predict_attendance, get_face_embeddings, train_classifier
from src.pipelines.voice_pipeline import get_voice_embedding
from src.database.db import get_all_students, create_student, get_student_subjects, get_student_attendance, unenroll_student_from_subject, get_subject_total_classes_map
from src.components.dialog_enroll import enroll_dialog
from src.components.subject_card import subject_card


def render_student_dashboard_tab(student_id: int):
    col_title, col_action = st.columns(2)
    with col_title:
        st.header('Your Enrolled Subjects')
    with col_action:
        if st.button('Enroll in Subject', type='primary', width='stretch'):
            enroll_dialog()

    st.divider()

    with st.spinner('Loading your enrolled subjects..'):
        enrolled_subjects = get_student_subjects(student_id)
        attendance_logs = get_student_attendance(student_id)

        # Extract subject IDs to batch-fetch total class counts in one query
        subject_ids = [sub_node['subject_id'] for sub_node in enrolled_subjects]
        total_classes_map = get_subject_total_classes_map(subject_ids)

    # Initialise per-subject attendance counters using the total classes map
    subject_attendance_stats = {}
    for sub_node in enrolled_subjects:
        sub_id = sub_node['subject_id']
        subject_attendance_stats[sub_id] = {
            "total": total_classes_map.get(sub_id, 0),
            "attended": 0
        }

    # Tally attended classes from the student's attendance log
    for attendance_log in attendance_logs:
        subject_id = attendance_log['subject_id']
        if subject_id in subject_attendance_stats:
            if attendance_log.get('is_present'):
                subject_attendance_stats[subject_id]['attended'] += 1

    # Render subject cards in a 2-column grid
    card_columns = st.columns(2)
    for index, subject_node in enumerate(enrolled_subjects):
        subject = subject_node['subjects']
        subject_id = subject['subject_id']

        stats = subject_attendance_stats.get(subject_id, {"total": 0, "attended": 0})

        def render_unenroll_button():
            if st.button("Unenroll from this course", type='tertiary', width='stretch', icon=':material/delete_forever:', key=f"unenroll_{subject_id}"):
                unenroll_student_from_subject(student_id, subject_id)
                st.toast(f'Unenrolled from {subject["name"]} successfully!')
                st.rerun()

        with card_columns[index % 2]:
            subject_card(
                name=subject['name'],
                code=subject['subject_code'],
                section=subject['section'],
                stats=[
                    ('📅', 'Total Classes', stats['total']),
                    ('✅', 'Attended', stats['attended']),
                ],
                footer_callback=render_unenroll_button
            )


def render_student_study_room_tab(student_id: int):
    st.header('💬 AI Study Room (Your Personal RAG Tutor)')
    st.info("Upload your class notes, textbooks, or syllabus in the sidebar, and chat with your AI Tutor about them!")

    # Deferred import to avoid loading heavy RAG dependencies on every page render
    from src.pipelines.rag_pipeline import ChromaStoreManager, chat_with_tutor

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        api_key = st.text_input("Enter your GROQ API Key to use the study room:", type="password")
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key
            st.rerun()
        else:
            st.warning("Please provide a Groq API Key to chat.")
            return

    # --- Sidebar: PDF Upload ---
    st.sidebar.subheader("📄 Upload Study Material")
    uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type=["pdf"])

    # Optional page range selector — useful for large textbooks where only one chapter is needed
    use_range = st.sidebar.toggle("📄 Limit Page Range", value=False, help="Enable this to extract only specific pages/chapters. Ideal for large textbooks!")
    start_page = None
    end_page = None
    if use_range:
        col_start, col_end = st.sidebar.columns(2)
        with col_start:
            start_page = st.number_input("Start Page", min_value=1, value=1, step=1)
        with col_end:
            end_page = st.number_input("End Page", min_value=1, value=50, step=1)
        if start_page > end_page:
            st.sidebar.warning("Start page must be <= End page.")

    store_manager = ChromaStoreManager()

    if uploaded_file:
        learned_files = store_manager.list_uploaded_files(student_id)
        if uploaded_file.name not in learned_files:
            if use_range and start_page > end_page:
                st.sidebar.error("Please fix the page range before uploading.")
            else:
                # Write the uploaded file to a temp path so the PDF parser can read it from disk
                temp_dir = os.path.join("data", "temp")
                os.makedirs(temp_dir, exist_ok=True)
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as temp_file:
                    temp_file.write(uploaded_file.getbuffer())

                progress_bar = st.sidebar.progress(0.0)
                status_text = st.sidebar.empty()

                def progress_callback(percent, message):
                    progress_bar.progress(percent)
                    status_text.text(message)

                try:
                    num_chunks = store_manager.add_pdf(
                        temp_path,
                        student_id,
                        start_page=start_page if use_range else None,
                        end_page=end_page if use_range else None,
                        progress_callback=progress_callback
                    )
                    progress_bar.progress(1.0)
                    status_text.text("Learning complete!")
                    st.sidebar.success(f"Successfully loaded '{uploaded_file.name}' ({num_chunks} chunks learned)!")
                    os.remove(temp_path)  # Clean up temp file after successful ingestion
                    time.sleep(1.5)
                    st.rerun()
                except Exception as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.sidebar.error(f"Failed to process PDF: {e}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)  # Clean up temp file even on failure

    # --- Sidebar: Learned Documents List ---
    learned_files = store_manager.list_uploaded_files(student_id)
    st.sidebar.divider()
    st.sidebar.subheader("📚 Learned Documents")

    if learned_files:
        for file in learned_files:
            st.sidebar.caption(f"✅ {file}")

        if st.sidebar.button("🗑️ Delete All Learned Materials", type="secondary"):
            store_manager.delete_all_files(student_id)
            st.sidebar.success("All learned materials deleted!")
            time.sleep(1)
            st.rerun()
    else:
        st.sidebar.info("No study notes uploaded yet. Drag one above to start!")

    # Style the bottom block background with a gradient fade to prevent chat messages overlapping
    st.markdown("""
        <style>
        /* Make inner containers transparent to prevent stacking gradient artifacts */
        [data-testid="stBottom"], 
        [data-testid="stBottom"] > div,
        .stChatFloatingInputContainer {
            background: transparent !important;
            background-color: transparent !important;
        }
        
        /* Apply premium fade gradient to the outermost bottom block container */
        [data-testid="stBottomBlock"],
        .stAppBottomBlockContainer {
            background: linear-gradient(180deg, rgba(255,255,255,0) 0%, rgba(255,255,255,1) 40%, rgba(255,255,255,1) 100%) !important;
            background-color: transparent !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # --- Chat Interface ---
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    # Replay full chat history on each rerun so the conversation stays visible
    for message in st.session_state.rag_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Add spacing at the bottom of the chat logs so scrolled messages clear the input box
    if st.session_state.rag_messages:
        st.space(120)

    if prompt := st.chat_input("E.g., Summarize Chapter 2, or Ask me 5 questions about this PDF"):
        st.session_state.rag_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                response_generator = chat_with_tutor(
                    query=prompt,
                    student_id=student_id,
                    api_key=api_key,
                    chat_history=st.session_state.rag_messages[:-1]  # Exclude the just-appended user message
                )
                full_response = st.write_stream(response_generator)
                st.session_state.rag_messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"Error during study chat: {e}")


def student_dashboard():
    student_data = st.session_state.student_data
    student_id = student_data['student_id']

    col_logo, col_welcome = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with col_logo:
        header_dashboard()
    with col_welcome:
        st.subheader(f"Welcome, {student_data['name']}")
        if st.button("Logout", type='secondary', key='loginbackbtn', icon=':material/logout:', use_container_width=True):
            st.session_state['is_logged_in'] = False
            del st.session_state.student_data  # Clear student data from session on logout
            st.rerun()

    st.space()

    # Default to dashboard tab on first render
    if "current_student_tab" not in st.session_state:
        st.session_state.current_student_tab = 'dashboard'

    # Tab buttons styled as primary (active) or tertiary (inactive)
    col_tab_dashboard, col_tab_study_room = st.columns(2)
    with col_tab_dashboard:
        dashboard_btn_type = "primary" if st.session_state.current_student_tab == 'dashboard' else "tertiary"
        if st.button('My Dashboard', type=dashboard_btn_type, width='stretch', icon=':material/school:'):
            st.session_state.current_student_tab = 'dashboard'
            st.rerun()
    with col_tab_study_room:
        study_room_btn_type = "primary" if st.session_state.current_student_tab == 'study_room' else "tertiary"
        if st.button('AI Study Room', type=study_room_btn_type, width='stretch', icon=':material/chat:'):
            st.session_state.current_student_tab = 'study_room'
            st.rerun()

    st.divider()

    if st.session_state.current_student_tab == 'dashboard':
        render_student_dashboard_tab(student_id)
        footer_dashboard()
    elif st.session_state.current_student_tab == 'study_room':
        render_student_study_room_tab(student_id)


def student_screen():
    style_background_dashboard()
    style_base_layout()

    # If already logged in, go straight to the dashboard
    if "student_data" in st.session_state:
        student_dashboard()
        return

    col_header, col_action = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with col_header:
        header_dashboard()
    with col_action:
        if st.button("Go back to Home", type='secondary', key='loginbackbtn'):
            st.session_state['login_type'] = None
            st.rerun()

    st.header('Login using FaceID', text_alignment='center')
    st.space()
    st.space()

    show_registration = False
    captured_photo = st.camera_input("Position your face in the center")

    if captured_photo:
        image_numpy = np.array(Image.open(captured_photo))

        with st.spinner('AI is scanning..'):
            detected_student_map, all_detected_student_ids, total_detected_faces = predict_attendance(image_numpy)

            if total_detected_faces == 0:
                st.warning('Face not found!')
            elif total_detected_faces > 1:
                st.warning('Multiple faces found')
            else:
                if detected_student_map:
                    # Single recognised face — retrieve full student record and log them in
                    student_id = list(detected_student_map.keys())[0]
                    all_students_list = get_all_students()
                    student_record = next((student for student in all_students_list if student['student_id'] == student_id), None)

                    if student_record:
                        st.session_state.is_logged_in = True
                        st.session_state.user_role = 'student'
                        st.session_state.student_data = student_record
                        st.toast(f"Welcome Back, {student_record['name']}!")
                        time.sleep(1)
                        st.rerun()
                else:
                    # Face detected but not matched — prompt new student to register
                    st.info('Face not recognized! You might be a new student!')
                    show_registration = True

    if show_registration:
        with st.container(border=True):
            st.header('Register new Profile')
            new_name = st.text_input("Enter your name", placeholder='E.g. Hamza Rizvi')

            st.subheader('Optional: Voice Enrollment')
            st.info("Enroll your voice for voice-only attendance")

            audio_data = None
            try:
                audio_data = st.audio_input('Record a short phrase like I am present, My name is Akash.')
            except Exception:
                st.error('Audio Data recording failed!')

            if st.button('Create Account', type='primary'):
                if new_name:
                    with st.spinner('Creating profile..'):
                        image_numpy = np.array(Image.open(captured_photo))
                        face_encodings = get_face_embeddings(image_numpy)

                        if face_encodings:
                            face_embedding = face_encodings[0].tolist()

                            # Voice embedding is optional; only computed if audio was recorded
                            voice_embedding = None
                            if audio_data:
                                voice_embedding = get_voice_embedding(audio_data.read())

                            student_creation_response = create_student(
                                new_name,
                                face_embedding=face_embedding,
                                voice_embedding=voice_embedding
                            )

                            if student_creation_response:
                                # Retrain the face classifier so the new student is immediately recognisable
                                train_classifier()
                                st.session_state.is_logged_in = True
                                st.session_state.user_role = 'student'
                                st.session_state.student_data = student_creation_response[0]
                                st.toast(f'Profile Created! Hi, {new_name}!')
                                time.sleep(1)
                                st.rerun()
                        else:
                            st.error("Couldn't capture your facial features for registration")
                else:
                    st.warning('Please enter your name!')

    footer_dashboard()