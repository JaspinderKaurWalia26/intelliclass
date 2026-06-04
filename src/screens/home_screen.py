import streamlit as st
from src.components.header import header_home
from src.components.footer import footer_home
from src.ui.base_layout import style_base_layout, style_background_home


def home_screen():

    style_base_layout()
    style_background_home()
    header_home()

    # ── Extra card & image polish ──────────────────────────────────────────
    st.markdown("""
        <style>
            /* Card column: flex column so button always sticks to bottom */
            div[data-testid="stColumn"] {
                display: flex !important;
                flex-direction: column !important;
                justify-content: space-between !important;
                min-height: 400px !important;
                transition: transform 0.3s ease, box-shadow 0.3s ease !important;
            }

            /* Centre every image inside a card */
            div[data-testid="stColumn"] img {
                display: block !important;
                margin: 0 auto !important;
            }

            /* Subtle top accent line per card */
            div[data-testid="stColumn"]:first-child {
                border-top: 4px solid #6366f1 !important;
            }
            div[data-testid="stColumn"]:last-child {
                border-top: 4px solid #f59e0b !important;
            }
        </style>
    """, unsafe_allow_html=True)

    # ── Page heading ───────────────────────────────────────────────────────
    st.markdown("""
        <div style='text-align:center; margin-top:-10px; margin-bottom:18px;'>
            <p style='color:#ffffff; font-size:18px; letter-spacing:2px;
                      font-weight:600; font-family:Outfit,sans-serif; margin:0;'>
                Select your role to continue
            </p>
            <p style='color:rgba(255,255,255,0.55); font-size:13px;
                      font-family:Outfit,sans-serif; margin:4px 0 0 0;'>
                Choose your role and your personalised experience awaits
            </p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    # ── Student Card ───────────────────────────────────────────────────────
    with col1:
        st.markdown("""
            <div style='margin-bottom:12px;'>
                <p style='font-family:Outfit,sans-serif; font-size:0.7rem; font-weight:700;
                          color:#6366f1; margin:0 0 2px 0; letter-spacing:2.5px;
                          text-transform:uppercase;'>
                    I'm a
                </p>
                <p style='font-family:Outfit,sans-serif; font-size:2.4rem; font-weight:800;
                          color:#111827; margin:0; line-height:1.05;'>
                    Student
                </p>
                <p style='font-family:Outfit,sans-serif; font-size:0.82rem;
                          color:#6b7280; margin:8px 0 0 0; line-height:1.55;'>
                    Login with Face ID and get AI-powered study help.
                </p>
                <!-- Feature pills -->
                <div style='display:flex; gap:6px; flex-wrap:wrap; margin-top:10px;'>
                    <span style='background:#eef2ff; color:#4f46e5; font-size:10px;
                                 font-weight:600; padding:3px 10px; border-radius:50px;
                                 font-family:Outfit,sans-serif;'>Face ID</span>
                    <span style='background:#eef2ff; color:#4f46e5; font-size:10px;
                                 font-weight:600; padding:3px 10px; border-radius:50px;
                                 font-family:Outfit,sans-serif;'>AI Study Help</span>
                    <span style='background:#eef2ff; color:#4f46e5; font-size:10px;
                                 font-weight:600; padding:3px 10px; border-radius:50px;
                                 font-family:Outfit,sans-serif;'>Progress Tracking</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
        st.image("https://i.ibb.co/7J0CnLgn/undraw-taking-notes-oyqz.png", width=190)
        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)

        if st.button(
            "Student Portal",
            type="primary",
            icon=":material/arrow_outward:",
            use_container_width=True,
            key="student_btn"
        ):
            st.session_state["login_type"] = "student"
            st.rerun()

    # ── Teacher Card ───────────────────────────────────────────────────────
    with col2:
        st.markdown("""
            <div style='margin-bottom:12px;'>
                <p style='font-family:Outfit,sans-serif; font-size:0.7rem; font-weight:700;
                          color:#6366f1; margin:0 0 2px 0; letter-spacing:2.5px;
                          text-transform:uppercase;'>
                    I'm a
                </p>
                <p style='font-family:Outfit,sans-serif; font-size:2.4rem; font-weight:800;
                          color:#111827; margin:0; line-height:1.05;'>
                    Teacher
                </p>
                <p style='font-family:Outfit,sans-serif; font-size:0.82rem;
                          color:#6b7280; margin:8px 0 0 0; line-height:1.55;'>
                    Manage classes, take attendance and track students.
                </p>
                <!-- Feature pills -->
                <div style='display:flex; gap:6px; flex-wrap:wrap; margin-top:10px;'>
                    <span style='background:#fffbeb; color:#d97706; font-size:10px;
                                 font-weight:600; padding:3px 10px; border-radius:50px;
                                 font-family:Outfit,sans-serif;'>Class Manager</span>
                    <span style='background:#fffbeb; color:#d97706; font-size:10px;
                                 font-weight:600; padding:3px 10px; border-radius:50px;
                                 font-family:Outfit,sans-serif;'>Attendance</span>
                    <span style='background:#fffbeb; color:#d97706; font-size:10px;
                                 font-weight:600; padding:3px 10px; border-radius:50px;
                                 font-family:Outfit,sans-serif;'>Analytics</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.image("https://i.ibb.co/Kcdr8nQz/undraw-lecture-hul3.png", width=178)
        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)

        if st.button(
            "Teacher Portal",
            type="primary",
            icon=":material/arrow_outward:",
            use_container_width=True,
            key="teacher_btn"
        ):
            st.session_state["login_type"] = "teacher"
            st.rerun()

    footer_home()