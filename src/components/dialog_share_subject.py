import streamlit as st
import segno
import io


@st.dialog("Share Class Link")
def share_subject_dialog(subject_name, subject_code):
    # Build the join URL using the subject code as a query parameter
    app_domain = "https://aiattendancesystem-9tp73pg7fzhdtgzwfqcp3w.streamlit.app/"
    join_url = f"{app_domain}/?join-code={subject_code}"

    st.header("Scan to Join")

    # Generate a QR code from the join URL
    qr_code_image = segno.make(join_url)

    # Render the QR code into an in-memory PNG buffer for display in Streamlit
    qr_bytes_buffer = io.BytesIO()
    qr_code_image.save(qr_bytes_buffer, kind='png', scale=10, border=1)

    col_link_details, col_qr_image = st.columns(2)

    # Left column: display the copyable join URL and subject code
    with col_link_details:
        st.markdown('### Copy Link')
        st.code(join_url, language="text")
        st.code(subject_code, language="text")
        st.info('Copy this link to share on WhatsApp or Email')

    # Right column: display the QR code image for scanning
    with col_qr_image:
        st.markdown('### Scan to Join')
        st.image(qr_bytes_buffer.getvalue(), caption='QR Code for class joining')