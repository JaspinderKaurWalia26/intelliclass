import streamlit as st
import numpy as np
import pandas as pd
import time
from PIL import Image
from datetime import datetime

from src.ui.base_layout import style_background_dashboard, style_base_layout
from src.components.header import header_dashboard
from src.components.footer import footer_dashboard
from src.components.subject_card import subject_card
from src.database.db import (
    check_teacher_exists,
    create_teacher,
    teacher_login,
    get_teacher_subjects,
    get_attendance_for_teacher,
    get_all_students
)
from src.components.dialog_create_subject import create_subject_dialog
from src.components.dialog_share_subject import share_subject_dialog
from src.components.dialog_add_photo import add_photos_dialog
from src.pipelines.face_pipeline import predict_attendance
from src.components.dialog_attendance_results import attendance_result_dialog
from src.components.dialog_voice_attendance import voice_attendance_dialog
from src.database.config import supabase


def teacher_screen():
    style_background_dashboard()
    style_base_layout()

    # Route to dashboard if already logged in, otherwise show login or register screen
    if "teacher_data" in st.session_state:
        teacher_dashboard()
    elif 'teacher_login_type' not in st.session_state or st.session_state.teacher_login_type == "login":
        teacher_screen_login()
    elif st.session_state.teacher_login_type == "register":
        teacher_screen_register()


def teacher_dashboard():
    teacher_data = st.session_state.teacher_data
    col_logo, col_welcome = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with col_logo:
        header_dashboard()
    with col_welcome:
        st.subheader(f"Welcome, {teacher_data['name']}")
        if st.button("Logout", type='secondary', key='loginbackbtn', icon=':material/logout:', use_container_width=True):
            st.session_state['is_logged_in'] = False
            del st.session_state.teacher_data  # Clear teacher data from session on logout
            st.rerun()

    st.space()

    # Default to take_attendance tab on first render
    if "current_teacher_tab" not in st.session_state:
        st.session_state.current_teacher_tab = 'take_attendance'

    # Tab buttons styled as primary (active) or tertiary (inactive)
    col_tab_take_attendance, col_tab_manage_subjects, col_tab_attendance_records, col_tab_ai_assistant = st.columns(4)

    with col_tab_take_attendance:
        attendance_tab_btn_type = "primary" if st.session_state.current_teacher_tab == 'take_attendance' else "tertiary"
        if st.button('Take Attendance', type=attendance_tab_btn_type, width='stretch', icon=':material/ar_on_you:'):
            st.session_state.current_teacher_tab = 'take_attendance'
            st.rerun()

    with col_tab_manage_subjects:
        manage_tab_btn_type = "primary" if st.session_state.current_teacher_tab == 'manage_subjects' else "tertiary"
        if st.button('Manage Subjects', type=manage_tab_btn_type, width='stretch', icon=':material/book_ribbon:'):
            st.session_state.current_teacher_tab = 'manage_subjects'
            st.rerun()

    with col_tab_attendance_records:
        records_tab_btn_type = "primary" if st.session_state.current_teacher_tab == 'attendance_records' else "tertiary"
        if st.button('Attendance Records', type=records_tab_btn_type, width='stretch', icon=':material/cards_stack:'):
            st.session_state.current_teacher_tab = 'attendance_records'
            st.rerun()

    with col_tab_ai_assistant:
        assistant_tab_btn_type = "primary" if st.session_state.current_teacher_tab == 'ai_assistant' else "tertiary"
        if st.button('AI Assistant', type=assistant_tab_btn_type, width='stretch', icon=':material/smart_toy:'):
            st.session_state.current_teacher_tab = 'ai_assistant'
            st.rerun()

    st.divider()

    if st.session_state.current_teacher_tab == "take_attendance":
        teacher_tab_take_attendance()
    elif st.session_state.current_teacher_tab == "manage_subjects":
        teacher_tab_manage_subjects()
    elif st.session_state.current_teacher_tab == "attendance_records":
        teacher_tab_attendance_records()
    elif st.session_state.current_teacher_tab == "ai_assistant":
        teacher_tab_ai_assistant()

    # Hide footer in AI Assistant tab to prevent overlapping with the floating chat input
    if st.session_state.current_teacher_tab != "ai_assistant":
        footer_dashboard()


def teacher_tab_take_attendance():
    teacher_id = st.session_state.teacher_data['teacher_id']
    st.header('Take AI Attendance')

    if 'attendance_images' not in st.session_state:
        st.session_state.attendance_images = []

    subjects_list = get_teacher_subjects(teacher_id)

    if not subjects_list:
        st.warning("You haven't created any subjects yet! Please create one to begin!")
        return

    # Build a label → subject_id map for the subject selector dropdown
    subject_options = {f"{subject['name']} - {subject['subject_code']}": subject['subject_id'] for subject in subjects_list}

    col_subject_select, col_add_photos = st.columns([3, 1], vertical_alignment='bottom')

    with col_subject_select:
        selected_subject_label = st.selectbox('Select Subject', options=list(subject_options.keys()))

    with col_add_photos:
        if st.button('Add Photos', type='primary', icon=':material/photo_prints:', width='stretch'):
            add_photos_dialog()

    selected_subject_id = subject_options[selected_subject_label]
    st.divider()

    # Display thumbnail gallery of all added classroom photos
    if st.session_state.attendance_images:
        st.header('Added Photos')
        gallery_columns = st.columns(4)

        for index, classroom_image in enumerate(st.session_state.attendance_images):
            with gallery_columns[index % 4]:
                st.image(classroom_image, width='stretch', caption=f'Photo {index + 1}')

    has_attendance_photos = bool(st.session_state.attendance_images)
    col_clear_photos, col_run_face_analysis, col_voice_attendance = st.columns(3)

    with col_clear_photos:
        if st.button('Clear all photos', width='stretch', type='tertiary', icon=':material/delete:', disabled=not has_attendance_photos):
            st.session_state.attendance_images = []
            st.rerun()

    with col_run_face_analysis:
        if st.button('Run Face Analysis', width='stretch', type='secondary', icon=':material/analytics:', disabled=not has_attendance_photos):
            with st.spinner('Deep scanning classroom photos...'):
                # Aggregate detected students across all uploaded photos
                detected_students_to_photos_map = {}
                total_unrecognized_faces = 0

                for index, classroom_image in enumerate(st.session_state.attendance_images):
                    classroom_image_numpy = np.array(classroom_image.convert('RGB'))
                    detected_students_map, unrecognized_faces_count, _ = predict_attendance(classroom_image_numpy)
                    total_unrecognized_faces += unrecognized_faces_count

                    if detected_students_map:
                        for student_id in detected_students_map.keys():
                            student_id_int = int(student_id)
                            # Track which photo(s) each student was detected in
                            detected_students_to_photos_map.setdefault(student_id_int, []).append(f"Photo {index + 1}")

                # Fetch enrolled students for the selected subject from Supabase
                enrolled_students_response = supabase.table('subject_students').select("*, students(*)").eq('subject_id', selected_subject_id).execute()
                enrolled_students_list = enrolled_students_response.data

                if not enrolled_students_list and not detected_students_to_photos_map and total_unrecognized_faces == 0:
                    st.warning('No students enrolled in this course and no faces detected.')
                else:
                    attendance_results_list = []
                    attendance_records_to_insert = []
                    current_timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
                    enrolled_student_ids = []

                    # Mark each enrolled student as present or absent based on face detections
                    if enrolled_students_list:
                        for student_subject_node in enrolled_students_list:
                            student_record = student_subject_node['students']
                            student_id_int = int(student_record['student_id'])
                            enrolled_student_ids.append(student_id_int)
                            detected_photo_sources = detected_students_to_photos_map.get(student_id_int, [])
                            is_student_present = len(detected_photo_sources) > 0

                            attendance_results_list.append({
                                "Name": student_record['name'],
                                "ID": student_id_int,
                                "Source": ", ".join(detected_photo_sources) if is_student_present else "-",
                                "Status": "✅ Present" if is_student_present else "❌ Absent"
                            })

                            attendance_records_to_insert.append({
                                'student_id': student_id_int,
                                'subject_id': selected_subject_id,
                                'timestamp': current_timestamp,
                                'is_present': bool(is_student_present)
                            })

                    # Flag students detected in photos but not enrolled in this subject
                    all_db_students_list = get_all_students()
                    student_id_to_record_map = {student['student_id']: student for student in all_db_students_list}

                    for student_id_int, detected_photo_sources in detected_students_to_photos_map.items():
                        if student_id_int not in enrolled_student_ids:
                            student_info = student_id_to_record_map.get(student_id_int, {})
                            student_name = student_info.get('name', 'Unknown Student')

                            attendance_results_list.append({
                                "Name": student_name,
                                "ID": student_id_int,
                                "Source": ", ".join(detected_photo_sources),
                                "Status": "⚠️ Present (Not Enrolled)"
                            })
                            attendance_records_to_insert.append({
                                'student_id': student_id_int,
                                'subject_id': selected_subject_id,
                                'timestamp': current_timestamp,
                                'is_present': True
                            })

                    # Add placeholder rows for faces that couldn't be matched to any student
                    for index in range(total_unrecognized_faces):
                        attendance_results_list.append({
                            "Name": f"Unrecognized Face {index + 1}",
                            "ID": "-",
                            "Source": "Photo",
                            "Status": "❓ Unknown Face"
                        })

                if attendance_results_list:
                    attendance_result_dialog(pd.DataFrame(attendance_results_list), attendance_records_to_insert)

    with col_voice_attendance:
        if st.button('Use Voice Attendance', type='primary', width='stretch', icon=':material/mic:'):
            voice_attendance_dialog(selected_subject_id)


def teacher_tab_manage_subjects():
    teacher_id = st.session_state.teacher_data['teacher_id']
    col_header, col_create_btn = st.columns(2)
    with col_header:
        st.header('Manage Subjects')
    with col_create_btn:
        if st.button('Create New Subject', width='stretch'):
            create_subject_dialog(teacher_id)

    subjects_list = get_teacher_subjects(teacher_id)
    if subjects_list:
        for subject in subjects_list:
            stats = [
                ("🫂", "Students", subject['total_students']),
                ("🕰️", "Classes", subject['total_classes']),
            ]

            # Default parameter binding prevents closure capturing the loop variable
            def render_share_button(sub_name=subject['name'], sub_code=subject['subject_code']):
                if st.button(f"Share Code: {sub_name}", key=f"share_{sub_code}", icon=":material/share:"):
                    share_subject_dialog(sub_name, sub_code)
                st.space()

            subject_card(
                name=subject['name'],
                code=subject['subject_code'],
                section=subject['section'],
                stats=stats,
                footer_callback=render_share_button
            )
    else:
        st.info("NO SUBJECTS FOUND. CREATE ONE ABOVE")


def teacher_tab_attendance_records():
    st.header('Attendance Records')
    teacher_id = st.session_state.teacher_data['teacher_id']
    attendance_records = get_attendance_for_teacher(teacher_id)

    if not attendance_records:
        st.info("No attendance records found.")
        return

    attendance_data_list = []
    for record in attendance_records:
        timestamp_str = record.get('timestamp')
        formatted_time = "N/A"
        timestamp_group = None

        if timestamp_str:
            # Truncate to seconds for grouping sessions that share the same batch timestamp
            timestamp_group = timestamp_str.split(".")[0]
            formatted_time = datetime.fromisoformat(timestamp_str).strftime("%Y-%m-%d %I:%M %p")

        student_name = record.get('students', {}).get('name', 'Unknown Student')

        attendance_data_list.append({
            "timestamp_group": timestamp_group,
            "Time": formatted_time,
            "Subject": record['subjects']['name'],
            "Subject Code": record['subjects']['subject_code'],
            "is_present": bool(record.get('is_present', False)),
            "Student Name": student_name
        })

    attendance_dataframe = pd.DataFrame(attendance_data_list)

    # Group by session and dynamically aggregate present and absent student names
    def aggregate_session(group):
        present_names = group[group['is_present'] == True]['Student Name'].tolist()
        absent_names = group[group['is_present'] == False]['Student Name'].tolist()
        
        present_count = len(present_names)
        total_count = len(group)
        
        return pd.Series({
            'Present_Count': present_count,
            'Total_Count': total_count,
            'Present Students': ", ".join(present_names) if present_names else "-",
            'Absent Students': ", ".join(absent_names) if absent_names else "-"
        })

    attendance_summary_dataframe = (
        attendance_dataframe.groupby(['timestamp_group', 'Time', 'Subject', 'Subject Code'])
        .apply(aggregate_session)
        .reset_index()
    )

    # Format counts into a readable attendance stat string for display
    attendance_summary_dataframe['Attendance Stats'] = (
        "✅ " + attendance_summary_dataframe['Present_Count'].astype(str) + " / "
        + attendance_summary_dataframe['Total_Count'].astype(str) + ' Students'
    )

    # Sort newest sessions first and drop internal grouping column before display
    display_records_dataframe = (
        attendance_summary_dataframe.sort_values(by='timestamp_group', ascending=False)
        [['Time', 'Subject', 'Subject Code', 'Attendance Stats', 'Present Students', 'Absent Students']]
    )

    st.dataframe(display_records_dataframe, width='stretch', hide_index=True)


from src.pipelines.ai_pipeline import chat_with_agent


def teacher_tab_ai_assistant():
    st.header('🤖 AI Teaching Assistant')
    st.info("Ask questions about your students' attendance, find defaulters, or get subject stats.")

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

    import os
    import time
    from src.pipelines.rag_pipeline import ChromaStoreManager

    # Resolve API key from environment; fall back to manual input if not set
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        api_key = st.text_input("Enter your GROQ API Key to use the assistant:", type="password")
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key
            st.rerun()
        else:
            st.warning("Please provide a Groq API Key to chat. You can get one from console.groq.com")
            return

    teacher_id = st.session_state.teacher_data['teacher_id']
    teacher_tag = f"teacher_{teacher_id}"

    # --- Sidebar: PDF Upload for Course Materials ---
    st.sidebar.subheader("📄 Upload Course Materials")
    st.sidebar.info("Upload syllabus, grading rules, policy PDFs to search via RAG.")
    uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type=["pdf"])

    store_manager = ChromaStoreManager()

    if uploaded_file:
        learned_files = store_manager.list_uploaded_files(teacher_tag)
        if uploaded_file.name not in learned_files:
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
                    teacher_tag,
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
    learned_files = store_manager.list_uploaded_files(teacher_tag)
    st.sidebar.divider()
    st.sidebar.subheader("📚 Course Materials")

    if learned_files:
        for file in learned_files:
            st.sidebar.caption(f"✅ {file}")

        if st.sidebar.button("🗑️ Delete All Course Materials", type="secondary"):
            store_manager.delete_all_files(teacher_tag)
            st.sidebar.success("All course materials deleted!")
            time.sleep(1)
            st.rerun()
    else:
        st.sidebar.info("No course materials uploaded yet. Drag one above to start!")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Replay full chat history on each rerun so the conversation stays visible
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Add spacing at the bottom of the chat logs so scrolled messages clear the input box
    if st.session_state.chat_messages:
        st.space(120)

    if prompt := st.chat_input("E.g., Which students have below 75% attendance?"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing data"):
                try:
                    # Pass only the last 10 messages to stay within the LLM's context window
                    chat_history = st.session_state.chat_messages[-10:]
                    response_text = chat_with_agent(teacher_id, chat_history, api_key)
                    st.markdown(response_text)
                    st.session_state.chat_messages.append({"role": "assistant", "content": response_text})
                except Exception as e:
                    st.error(f"Error during AI processing: {e}")


def login_teacher(username: str, password_plain: str) -> bool:
    """Validate credentials and populate session state on success; returns True if login succeeded."""
    if not username or not password_plain:
        return False

    teacher_record = teacher_login(username, password_plain)

    if teacher_record:
        st.session_state.user_role = 'teacher'
        st.session_state.teacher_data = teacher_record
        st.session_state.is_logged_in = True
        return True

    return False


def teacher_screen_login():
    col_logo, col_welcome = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with col_logo:
        header_dashboard()
    with col_welcome:
        if st.button("Go back to Home", type='secondary', key='loginbackbtn'):
            st.session_state['login_type'] = None
            st.rerun()

    st.header('Login using password', text_alignment='center')
    st.space()
    st.space()

    teacher_username = st.text_input("Enter username", placeholder='ananyaroy')
    teacher_password = st.text_input("Enter password", type='password', placeholder="Enter password")

    st.divider()
    col_login_button, col_register_button = st.columns(2)

    with col_login_button:
        if st.button('Login', icon=':material/passkey:', width='stretch'):
            if login_teacher(teacher_username, teacher_password):
                st.toast("Welcome back!", icon="👋")
                time.sleep(1)
                st.rerun()
            else:
                st.error("Invalid username and password combo")

    with col_register_button:
        if st.button('Register Instead', type="primary", icon=':material/passkey:', width='stretch'):
            st.session_state.teacher_login_type = 'register'
            st.rerun()

    footer_dashboard()


def register_teacher(teacher_username: str, teacher_name: str, teacher_password_plain: str, teacher_password_confirm: str) -> tuple:
    """Validate registration fields and create the teacher account; returns (success, message)."""
    if not teacher_username or not teacher_name or not teacher_password_plain:
        return False, "All fields are required!"
    if check_teacher_exists(teacher_username):
        return False, "Username already taken"
    if teacher_password_plain != teacher_password_confirm:
        return False, "Passwords do not match"

    try:
        create_teacher(teacher_username, teacher_password_plain, teacher_name)
        return True, "Successfully Created! Login Now"
    except Exception as e:
        return False, f"Unexpected Error: {e}"


def teacher_screen_register():
    col_logo, col_welcome = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with col_logo:
        header_dashboard()
    with col_welcome:
        if st.button("Go back to Home", type='secondary', key='loginbackbtn'):
            st.session_state['login_type'] = None
            st.rerun()

    st.header('Register your teacher profile')
    st.space()
    st.space()

    teacher_username = st.text_input("Enter username", placeholder='ananyaroy')
    teacher_name = st.text_input("Enter name", placeholder='Ananya Roy')
    teacher_password = st.text_input("Enter password", type='password', placeholder="Enter password")
    teacher_password_confirm = st.text_input("Confirm your password", type='password', placeholder="Enter password")

    st.divider()
    col_register_button, col_login_button = st.columns(2)

    with col_register_button:
        if st.button('Register now', icon=':material/passkey:', width='stretch'):
            success, message = register_teacher(teacher_username, teacher_name, teacher_password, teacher_password_confirm)
            if success:
                st.success(message)
                time.sleep(2)
                # Redirect to login screen after successful registration
                st.session_state.teacher_login_type = "login"
                st.rerun()
            else:
                st.error(message)

    with col_login_button:
        if st.button('Login Instead', type="primary", icon=':material/passkey:', width='stretch'):
            st.session_state.teacher_login_type = 'login'
            st.rerun()

    footer_dashboard()