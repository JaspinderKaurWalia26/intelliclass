import streamlit as st
from src.database.db import create_attendance

def show_attendance_result(attendance_report_dataframe, attendance_logs_list):
    st.write('Please review attendance before confirming.')

    # Display the attendance report as a styled dataframe without row index
    st.dataframe(attendance_report_dataframe, hide_index=True, width='stretch')

    col_discard_button, col_confirm_button = st.columns(2)

    # Discard: clear attendance images and results, then rerun to reset the view
    with col_discard_button:
        if st.button('Discard', width='stretch'):
            st.session_state.voice_attendance_results = None
            st.session_state.attendance_images = []
            st.rerun()

    # Confirm: save attendance logs to the database, clear session state, and rerun
    with col_confirm_button:
        if st.button('Confirm & Save', width='stretch', type='primary'):
            try:
                create_attendance(attendance_logs_list)
                st.toast("Attendance taken")
                st.session_state.attendance_images = []
                st.session_state.voice_attendance_results = None
                st.rerun()
            except Exception as database_sync_exception:
                # Show error message if database sync fails
                st.error(f'Sync failed! Error: {database_sync_exception}')


# Dialog wrapper to display the attendance result review UI in a modal
@st.dialog("Attendance Reports")
def attendance_result_dialog(attendance_report_dataframe, attendance_logs_list):
    show_attendance_result(attendance_report_dataframe, attendance_logs_list)