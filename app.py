import streamlit as st
import textwrap

from src.predict import (
    load_model,
    predict,
    MODEL_CONFIGS,
    DEVICE
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Humanitarian Text Classification",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* -------------------------
   GLOBAL FONT & BACKGROUND
-------------------------- */

@import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: "Times New Roman", Georgia, serif !important;
}

.stApp {
    background-color: #f8f5f0;
    background-image:
        radial-gradient(at 10% 10%, rgba(255, 190, 210, 0.55) 0px, transparent 45%),
        radial-gradient(at 90% 10%, rgba(190, 210, 255, 0.60) 0px, transparent 45%),
        radial-gradient(at 85% 85%, rgba(220, 195, 255, 0.55) 0px, transparent 45%),
        radial-gradient(at 15% 90%, rgba(190, 235, 205, 0.55) 0px, transparent 45%),
        radial-gradient(at 50% 50%, rgba(255, 235, 185, 0.45) 0px, transparent 55%);
    background-attachment: fixed;
}

/* Main content */

.block-container {
    max-width: 1200px;
    padding-top: 3rem;
    padding-bottom: 5rem;
}

/* -------------------------
   TYPOGRAPHY
-------------------------- */

h1, h2, h3, h4 {
    font-family: "Times New Roman", Georgia, serif !important;
    color: #252525 !important;
}

h1 {
    font-size: 3.5rem !important;
    font-weight: bold !important;
    line-height: 1.05 !important;
    letter-spacing: -1.5px;
}

h2 {
    font-size: 2.2rem !important;
    font-weight: bold !important;
}

h3 {
    font-size: 1.5rem !important;
}

p, label, span, div {
    font-family: "Times New Roman", Georgia, serif;
    color: #333333;
}

p {
    font-size: 1.1rem;
    line-height: 1.6;
}

/* -------------------------
   NEWSPAPER HEADER
-------------------------- */

.masthead {
    text-align: center;
    padding: 1.5rem 0 1.2rem 0;
    border-top: 3px solid #292929;
    border-bottom: 1px solid #292929;
    margin-bottom: 2rem;
}

.masthead-kicker {
    font-size: 0.9rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #666666;
    margin-bottom: 1rem;
}

.masthead-title {
    font-family: "Times New Roman", Georgia, serif;
    font-size: 3.8rem;
    font-weight: bold;
    line-height: 1;
    letter-spacing: -1.5px;
    color: #202020;
}

.masthead-subtitle {
    font-size: 1.1rem;
    font-style: italic;
    color: #555555;
    margin-top: 1rem;
}

.masthead-meta {
    display: flex;
    justify-content: space-between;
    border-top: 1px solid #999999;
    margin-top: 1.2rem;
    padding-top: 0.7rem;
    font-size: 0.85rem;
    color: #666666;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* -------------------------
   SECTION HEADINGS
-------------------------- */

.section-heading {
    font-size: 2rem;
    font-weight: bold;
    border-bottom: 2px solid #333333;
    padding-bottom: 0.6rem;
    margin-top: 2.5rem;
    margin-bottom: 1.5rem;
}

/* -------------------------
   INPUT AREA
-------------------------- */

.stTextArea textarea {
    font-family: "Times New Roman", Georgia, serif !important;
    font-size: 1.1rem !important;
    background: rgba(255, 255, 255, 0.65) !important;
    border: 1px solid #b9b3aa !important;
    border-radius: 3px !important;
    color: #292929 !important;
}

.stTextArea textarea:focus {
    border: 1px solid #555555 !important;
    box-shadow: 0 0 0 1px #555555 !important;
}


/* -------------------------
   BUTTON
-------------------------- */

.stButton > button {
    font-family: "Times New Roman", Georgia, serif !important;
    font-size: 1.1rem !important;
    font-weight: bold !important;
    letter-spacing: 1px;
    color: #39334a !important;
    background: #e6dcf4 !important;
    border: 1px solid #c9b8df !important;
    border-radius: 2px !important;
    padding: 0.65rem 2rem !important;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #d7c7eb !important;
    border-color: #b9a3d4 !important;
    color: #30283d !important;
}

.stButton > button:focus {
    box-shadow: 0 0 0 2px rgba(185, 163, 212, 0.35) !important;
}


/* -------------------------
   RESULT CARDS
-------------------------- */

.result-card {
    background: rgba(255, 255, 255, 0.58);
    border: 1px solid rgba(70, 70, 70, 0.35);
    border-top: 3px solid #333333;
    padding: 1.5rem;
    min-height: 190px;
    margin-bottom: 1rem;
}

.result-model {
    font-size: 1.5rem;
    font-weight: bold;
    border-bottom: 1px solid #aaa;
    padding-bottom: 0.7rem;
    margin-bottom: 1rem;
}

.result-label {
    font-size: 1.2rem;
    font-weight: bold;
    line-height: 1.5;
    overflow-wrap: anywhere;
}

.result-confidence {
    font-size: 2.4rem;
    font-weight: bold;
    margin: 0.4rem 0;
}

/* -------------------------
   STATUS BOXES
-------------------------- */

.status-box {
    background: rgba(255, 255, 255, 0.55);
    border: 1px solid #888888;
    padding: 1rem 1.2rem;
    font-size: 1.1rem;
    margin: 1rem 0;
}

/* -------------------------
   PROBABILITY
-------------------------- */

.probability-label {
    font-size: 1rem;
    font-weight: bold;
    margin-top: 0.8rem;
}

/* -------------------------
   EXPANDER
-------------------------- */

.streamlit-expanderHeader {
    font-family: "Times New Roman", Georgia, serif !important;
    font-size: 1.1rem !important;
    font-weight: bold !important;
    background: rgba(255, 255, 255, 0.45) !important;
    border: 1px solid #aaa !important;
}

.streamlit-expanderContent {
    background: rgba(255, 255, 255, 0.35) !important;
    border: 1px solid #aaa !important;
}

/* -------------------------
   DIVIDER & FOOTER
-------------------------- */

hr {
    border: none;
    border-top: 1px solid #777777;
    margin: 2rem 0;
}

.footer {
    text-align: center;
    border-top: 2px solid #333333;
    padding-top: 1rem;
    margin-top: 4rem;
    color: #666666;
    font-size: 0.95rem;
    font-style: italic;
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}


/* =========================================================
   LIGHT PASTEL THEME OVERRIDES
   ========================================================= */

/* Main application */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #f8f5f0 !important;
    color: #292929 !important;
}

/* Main content surfaces */
[data-testid="stMainBlockContainer"] {
    background: transparent !important;
}

/* All standard text */
.stMarkdown,
.stMarkdown p,
.stMarkdown li,
.stMarkdown strong,
.stText,
.stCaption,
label,
[data-testid="stWidgetLabel"] p {
    color: #292929 !important;
}

/* Headings */
h1, h2, h3, h4,
.section-heading,
.masthead-title {
    color: #171717 !important;
}

/* Text input */
.stTextArea textarea,
.stTextInput input {
    background: rgba(255, 255, 255, 0.88) !important;
    color: #202020 !important;
    border: 1.5px solid #292929 !important;
    border-radius: 4px !important;
    caret-color: #292929 !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #777078 !important;
    opacity: 1 !important;
}

/* Text input focus */
.stTextArea textarea:focus,
.stTextInput input:focus {
    background: #ffffff !important;
    border: 1.5px solid #292929 !important;
    box-shadow: 0 0 0 2px rgba(210, 190, 225, 0.5) !important;
}

/* Buttons */
.stButton > button {
    background: #e6dcf4 !important;
    color: #29213a !important;
    border: 1.5px solid #292929 !important;
}

.stButton > button:hover {
    background: #d7c7eb !important;
    color: #20172f !important;
}

/* Prediction cards */
.result-card {
    background: linear-gradient(
        145deg,
        rgba(255, 238, 242, 0.96),
        rgba(244, 237, 255, 0.96),
        rgba(235, 246, 255, 0.96)
    ) !important;
    border: 1.5px solid #292929 !important;
    border-top: 4px solid #292929 !important;
    color: #202020 !important;
}

.result-card div,
.result-model,
.result-label,
.result-confidence {
    color: #202020 !important;
}

/* Comparison panel */
.status-box {
    background: linear-gradient(
        110deg,
        #e4f2e6,
        #e7effb,
        #f5e8f2
    ) !important;
    border: 1.5px solid #292929 !important;
    color: #202020 !important;
}

/* Streamlit success message */
[data-testid="stAlert"] {
    background: #e1f0e4 !important;
    border: 1.5px solid #292929 !important;
    color: #202020 !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #202020 !important;
}

/* Warning message */
[data-testid="stAlert"][data-baseweb="notification"] {
    color: #202020 !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.78) !important;
    border: 1.5px solid #292929 !important;
    border-radius: 4px !important;
}

[data-testid="stExpander"] summary {
    background: #eee5f7 !important;
    color: #202020 !important;
}

[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {
    color: #202020 !important;
}

[data-testid="stExpander"] details,
[data-testid="stExpander"] div {
    color: #202020 !important;
}

/* Probability progress bars */
[data-testid="stProgress"] {
    background: #eee5f7 !important;
}

[data-testid="stProgress"] > div {
    background: #e3d8f0 !important;
}

/* Progress indicator */
[data-testid="stProgress"] div[role="progressbar"] {
    background-color: #b69bcf !important;
}

/* Spinner */
.stSpinner,
.stSpinner p {
    color: #292929 !important;
}

/* Divider */
hr {
    border-top: 1.5px solid #292929 !important;
    opacity: 0.8;
}

/* Footer */
.footer {
    color: #292929 !important;
    border-top: 2px solid #292929 !important;
}

/* Prevent dark code surfaces from appearing in normal content */
[data-testid="stMarkdownContainer"] pre {
    background: #f4edf7 !important;
    color: #292929 !important;
    border: 1px solid #292929 !important;
}

/* SUCCESS MESSAGE */

.success-message {
    background: linear-gradient(
        110deg,
        #dcefe2,
        #dcebf8,
        #f1e3f0
    );
    color: #202020 !important;
    border: 1.5px solid #292929;
    border-radius: 7px;
    padding: 1rem 1.2rem;
    font-family: "Times New Roman", Georgia, serif;
    font-size: 1.1rem;
    font-weight: bold;
    margin: 1rem 0 2rem 0;
}

.result-card,
.result-card * {
    color: #202020 !important;
}

.result-card {
    background: linear-gradient(
        145deg,
        #fff0f1,
        #f0e9fa,
        #e7f1fc
    ) !important;
    border: 1.5px solid #292929 !important;
    border-top: 4px solid #292929 !important;
}

.result-card hr {
    border-top: 1px solid #292929 !important;
}


/* FORM SUBMIT BUTTON */

[data-testid="stFormSubmitButton"] button {
    font-family: "Times New Roman", Georgia, serif !important;
    font-size: 1.1rem !important;
    font-weight: bold !important;
    letter-spacing: 1px !important;
    color: #39334a !important;
    background: #e6dcf4 !important;
    border: 1.5px solid #292929 !important;
    border-radius: 2px !important;
    padding: 0.65rem 2rem !important;
    transition: all 0.2s ease !important;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #d7c7eb !important;
    border-color: #292929 !important;
    color: #30283d !important;
}

[data-testid="stFormSubmitButton"] button:focus {
    box-shadow: 0 0 0 2px rgba(185, 163, 212, 0.35) !important;
}


</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def get_model(model_name):
    return load_model(model_name)


# =========================================================
# NEWSPAPER HEADER
# =========================================================

header_html = f"""
<div class="masthead">
    <div class="masthead-kicker">Deep Learning  • Humanitarian</div>
    <div class="masthead-title">Humanitarian Text<br>Classification</div>
    <div class="masthead-subtitle">An Automated Text Classification System Using BERTweet Models</div>
    <div class="masthead-meta">
        <span>Model Demonstration</span>
        <span>Device: {str(DEVICE).upper()}</span>
    </div>
</div>
"""

st.html(header_html)


# =========================================================
# INTRODUCTION
# =========================================================

st.markdown("""
<div style="font-size: 1.15rem; text-align: justify; margin-bottom: 2rem;">

This system classifies humanitarian-related text into ten categories.
Classification is performed using two Transformer-based models, BERTweet and DAPT-BERTweet.

Enter an English text to view predictions from both models.

</div>
""", unsafe_allow_html=True)


# =========================================================
# TEXT INPUT
# =========================================================

st.markdown(
    '<div class="section-heading">Text Classification</div>',
    unsafe_allow_html=True
)

with st.form("classification_form", clear_on_submit=False):

    text_input = st.text_area(
        "Please enter some text before classification.",
        placeholder="Example: We need urgent medical supplies and rescue assistance.",
        height=160,
        label_visibility="visible"
    )

    classify_button = st.form_submit_button(
        "CLASSIFY TEXT",
        use_container_width=False
    )


# =========================================================
# PREDICTION
# =========================================================

if classify_button:

    if not text_input.strip():

        st.warning("Silakan masukkan teks terlebih dahulu.")

    else:

        with st.spinner("Sedang melakukan klasifikasi..."):

            results = {}

            for model_name in MODEL_CONFIGS:

                model, tokenizer = get_model(model_name)

                results[model_name] = predict(
                    text_input,
                    model,
                    tokenizer
                )

        st.html("""
        <div class="success-message">
            Classification completed successfully.
        </div>
        """)

        # ---------------------------------------------
        # PREDICTION RESULTS
        # ---------------------------------------------

        st.markdown(
            '<div class="section-heading">Prediction Results</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        for col, model_name in zip(
            [col1, col2],
            MODEL_CONFIGS.keys()
        ):

            result = results[model_name]

            with col:

                card_html = f"""
                <div class="result-card">
                    <div class="result-model">
                        {model_name}
                    </div>

                    <div>Confidence</div>

                    <div class="result-confidence">
                        {result['confidence'] * 100:.2f}%
                    </div>

                    <hr>

                    <div>Predicted Label</div>

                    <div class="result-label">
                        {result['label']}
                    </div>
                </div>
                """

                st.html(card_html)


        # ---------------------------------------------
        # MODEL COMPARISON
        # ---------------------------------------------

        st.markdown(
            '<div class="section-heading">Model Comparison</div>',
            unsafe_allow_html=True
        )


        if results["BERTweet"]["label"] == results["DAPT-BERTweet"]["label"]:

            comparison_html = """
            <div class="status-box">
                <strong>Agreement:</strong>
                Both models produced the same predicted category.
            </div>
            """

        else:

            comparison_html = """
            <div class="status-box">
                <strong>Disagreement:</strong>
                The models produced different predicted categories.
            </div>
            """

        st.html(comparison_html)

        # ---------------------------------------------
        # CLASS PROBABILITIES
        # ---------------------------------------------

        st.markdown(
            '<div class="section-heading">Class Probability Details</div>',
            unsafe_allow_html=True
        )

        for model_name, result in results.items():

            with st.expander(f"{model_name} — Class Probabilities"):

                sorted_probs = sorted(
                    result["probabilities"].items(),
                    key=lambda item: item[1],
                    reverse=True
                )

                for label, probability in sorted_probs:

                    st.markdown(
                        f'<div class="probability-label">{label} — {probability * 100:.2f}%</div>',
                        unsafe_allow_html=True
                    )

                    st.progress(probability)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    Machine Learning II Project
    Noviana Nur Aisyah - 2310817120005

</div>
""", unsafe_allow_html=True)
