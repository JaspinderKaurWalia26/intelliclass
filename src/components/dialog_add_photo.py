import streamlit as st
from PIL import Image


@st.dialog("Capture or upload photos")
def add_photos_dialog():
    st.write('Add classroom photos to scan for attendance')

    # Initialize photo tab state to 'camera' if not already set
    if 'photo_tab' not in st.session_state:
        st.session_state.photo_tab = 'camera'

    col_camera_tab_button, col_upload_tab_button = st.columns(2)

    # Highlight the active tab button as primary, inactive as tertiary
    with col_camera_tab_button:
        camera_button_style_type = "primary" if st.session_state.photo_tab == 'camera' else 'tertiary'
        if st.button('Camera', type=camera_button_style_type, width='stretch'):
            st.session_state.photo_tab = 'camera'

    with col_upload_tab_button:
        upload_button_style_type = "primary" if st.session_state.photo_tab == 'upload' else 'tertiary'
        if st.button('Upload photos', type=upload_button_style_type, width='stretch'):
            st.session_state.photo_tab = 'upload'

    # Camera tab: capture a photo and add it to attendance images list
    if st.session_state.photo_tab == 'camera':
        captured_camera_photo = st.camera_input('Take Snapshot', key='dialog_cam')
        if captured_camera_photo:
            st.session_state.attendance_images.append(Image.open(captured_camera_photo))
            st.toast('Photo Captured')
            st.rerun()

    # Upload tab: allow multiple image uploads and add each to attendance images list
    if st.session_state.photo_tab == 'upload':
        uploaded_files = st.file_uploader('Choose image files', type=['jpg', 'png', 'jpeg'], accept_multiple_files=True, key='dialog_upload')
        if uploaded_files:
            for uploaded_image_file in uploaded_files:
                st.session_state.attendance_images.append(Image.open(uploaded_image_file))
            st.toast('Photo Uploaded Successfully')
            st.rerun()

    st.divider()
    # Close the dialog and rerun to reflect updated attendance images
    if st.button('Done', type='primary', width='stretch'):
        st.rerun()