import streamlit as st

    
def header_home():
    logo_url = "https://i.ibb.co/Y7xtp1FC/intelliclass-logo.png"
    st.markdown(f"""
        <div style="text-align:center; margin-bottom:-60px;">
            <img src='{logo_url}' 
                 style='height:220px; display:block; margin:0 auto;' />
        </div>
    """, unsafe_allow_html=True)
   
def header_dashboard():
    logo_url = "https://i.ibb.co/Y7xtp1FC/intelliclass-logo.png"
    
    st.markdown(f"""
        <div style="text-align:left; margin-bottom:10px;">
            <img src='{logo_url}' style='height:160px; display:block;' />
        </div>   
    """, unsafe_allow_html=True)