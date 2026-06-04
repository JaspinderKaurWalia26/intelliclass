import streamlit as st
from supabase import create_client, Client

# Initialise the Supabase client using credentials stored in Streamlit secrets
supabase: Client = create_client(
    st.secrets["SUPABASE_URL"],
    st.secrets["SUPABASE_KEY"]
)