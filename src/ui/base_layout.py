import streamlit as st


def style_background_home():
    # Apply ONLY Home Page background and card styling
    st.markdown("""
        <style>

            /* Home Screen Background */
            .stApp {
                background: #4F46E5 !important;
            }

            /* Student & Teacher Cards */
            .stApp div[data-testid="stColumn"]{
                background: #FFFFFF !important;
                padding: 2.5rem !important;
                border-radius: 1.5rem !important;

                box-shadow: 0 8px 24px rgba(0,0,0,0.12) !important;
                border: 1px solid rgba(255,255,255,0.3);

                transition: all 0.3s ease !important;
            }

            /* Card Hover */
            .stApp div[data-testid="stColumn"]:hover{
                transform: translateY(-6px);
                box-shadow: 0 16px 40px rgba(0,0,0,0.18) !important;
            }

        </style>
    """, unsafe_allow_html=True)
    

def style_background_dashboard():
    st.markdown("""
        <style>
            .stApp {
                background: #F1F0FF !important;
            }

            /* ── Form white card — login & register pages ── */
            section.main > div.block-container {
                background: white !important;
                border-radius: 24px !important;
                box-shadow: 0 8px 32px rgba(79,70,229,0.10) !important;
                max-width: 600px !important;
                margin: 2rem auto !important;
                padding: 2.5rem 3rem !important;
            }

            /* ── Input fields bordered + rounded ── */
            div[data-testid="stTextInput"] input {
                border: 1.5px solid #e0e0f0 !important;
                border-radius: 12px !important;
                padding: 12px 16px !important;
                font-family: Outfit, sans-serif !important;
                font-size: 0.9rem !important;
                background: #fafafa !important;
                transition: border-color 0.2s ease !important;
            }

            div[data-testid="stTextInput"] input:focus {
                border-color: #6366f1 !important;
                background: white !important;
                box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
            }

            div[data-testid="stTextInput"] label p {
                font-family: Outfit, sans-serif !important;
                font-size: 0.82rem !important;
                font-weight: 600 !important;
                color: #374151 !important;
            }
        </style>
    """, unsafe_allow_html=True)
    

    

def style_base_layout():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Climate+Crisis:YEAR@1979&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@100..900&display=swap');

            #MainMenu, footer, header {
                visibility: hidden;
            }
                
            .block-container {
                padding-top:1.5rem !important;
            }

            h1 {
                font-family: 'Climate Crisis', sans-serif !important;
                font-size: 3.5rem !important;
                line-height:1.1 !important;
                margin-bottom:0rem !important;
            }

            h2 {
                font-family: 'Climate Crisis', sans-serif !important;
                font-size: 2rem !important;
                line-height:0.9 !important;
                margin-bottom:0rem !important;
            }
                
            h3, h4, p {
                font-family: 'Outfit', sans-serif;
            }

            button{
                border-radius: 1.5rem !important;
                background-color: #4F46E5 !important;
                color: white !important;
                padding: 10px 20px !important;
                border: none !important;
                transition: transform 0.25s ease-in-out, box-shadow 0.25s ease-in-out !important;
                }

            button[kind="secondary"]{
                border-radius: 1.5rem !important;
                background-color: #DB2777 !important;
                color: white !important;
                padding: 10px 20px !important;
                border: none !important;
                transition: transform 0.25s ease-in-out, box-shadow 0.25s ease-in-out !important;
                }

            button[kind="tertiary"]{
                border-radius: 1.5rem !important;
                background-color: #0F172A !important;
                color: white !important;
                padding: 10px 20px !important;
                border: none !important;
                transition: transform 0.25s ease-in-out, box-shadow 0.25s ease-in-out !important;
                }

            button:hover{
                transform: scale(1.05);
                box-shadow: 0 4px 16px rgba(79, 70, 229, 0.3) !important;
            }

            /* ── NEW: Input fields bordered + rounded ── */
            div[data-testid="stTextInput"] input {
                border: 1.5px solid #e0e0f0 !important;
                border-radius: 12px !important;
                padding: 12px 16px !important;
                font-family: Outfit, sans-serif !important;
                font-size: 0.9rem !important;
                background: #fafafa !important;
                transition: border-color 0.2s ease !important;
            }

            div[data-testid="stTextInput"] input:focus {
                border-color: #6366f1 !important;
                background: white !important;
                box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
            }

            div[data-testid="stTextInput"] label p {
                font-family: Outfit, sans-serif !important;
                font-size: 0.82rem !important;
                font-weight: 600 !important;
                color: #374151 !important;
            }

            /* ── NEW: Registration form white card ── */
            .stApp div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
                background: white !important;
                border-radius: 24px !important;
                padding: 2rem !important;
                box-shadow: 0 8px 32px rgba(79,70,229,0.10) !important;
                max-width: 560px !important;
                margin: 0 auto !important;
            }

        </style>  
    """, unsafe_allow_html=True)