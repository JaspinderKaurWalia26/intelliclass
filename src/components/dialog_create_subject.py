import streamlit as st 
from src.database.db import create_subject

@st.dialog("Create New Subject")
def create_subject_dialog(teacher_id):
    st.write("Enter the details of new subject")

    # Input fields for the new subject details
    subject_code = st.text_input("Subject Code", placeholder="CS101")
    subject_name = st.text_input("Subject Name", placeholder="Introduction to Computer Science")
    subject_section = st.text_input("Section", placeholder="A")
    
    if st.button("Create Subject Now", type='primary', width='stretch'):
        # Proceed only if all fields are filled
        if subject_code and subject_name and subject_section:
            try:
                # Save the new subject to the database and close the dialog
                create_subject(subject_code, subject_name, subject_section, teacher_id)
                st.toast("Subject Created Successfully!")
                st.rerun()
            except Exception as e:
                # Display error if subject creation fails
                st.error(f"Error: {str(e)}")
        else:
            # Warn the user if any field is left empty
            st.warning("Please fill all the fields")