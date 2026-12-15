"""COVID-19 chest X-ray classification: defense presentation.

Run from the project root:  streamlit run app/streamlit_app.py
"""
import streamlit as st

import sections

st.set_page_config(page_title="COVID-19 X-ray classification", page_icon="🫁", layout="wide")

PAGES = [
    (sections.introduction, "Introduction", "1.5 min"),
    (sections.data, "Data", "3 min"),
    (sections.preprocessing, "Pre-processing", "1.5 min"),
    (sections.modeling, "Modeling", "3 min"),
    (sections.results, "Results", "3 min"),
    (sections.interpretation, "Interpretation", "3.5 min"),
    (sections.demo, "Demo", "3 min"),
    (sections.conclusion, "Conclusion", "1.5 min"),
]

with st.sidebar:
    st.markdown("### COVID-19 chest X-rays")
    st.caption("Alaleh Sadraee · Liora Data Scientist program · defense 15 December 2026")
    st.markdown("**Timing (20 min)**")
    st.markdown("\n".join(f"- {title}: {minutes}" for _, title, minutes in PAGES))

nav = st.navigation([st.Page(fn, title=title, url_path=title.lower().replace(" ", "-").replace("-", "_"))
                     for fn, title, _ in PAGES], position="top")
nav.run()
