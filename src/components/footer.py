import streamlit as st


def footer_home():
    # Render a centered light-indigo-text footer for the home page
    st.markdown("""
        <div style="margin-top:2rem; display:flex; gap:6px; justify-content:center; align-items:center">
            <p style="font-weight:bold; color:#c7d2fe; margin:0; font-family:'Outfit', sans-serif;">
                Powered by AI, crafted by Jaspinder Kaur 🎓
            </p>
        </div>
    """, unsafe_allow_html=True)


def footer_dashboard():
    # Render a centered indigo-text footer for the dashboard page
    st.markdown("""
        <div style="margin-top:2rem; display:flex; gap:6px; justify-content:center; align-items:center">
            <p style="font-weight:bold; color:#4F46E5; margin:0; font-family:'Outfit', sans-serif;">
                Powered by AI, crafted by Jaspinder Kaur 🎓
            </p>
        </div>
    """, unsafe_allow_html=True)