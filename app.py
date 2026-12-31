
import streamlit as st
from transformers import pipeline
import time

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NeuralLab | AI Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. MODEL LOADERS
# =========================================================

@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        framework="pt"
    )


@st.cache_resource(show_spinner=False)
def load_zero_shot_model():
    return pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1",
        framework="pt"
    )


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080d1b;
    color: #f5f7ff;
}

[data-testid="stSidebar"] {
    background: #11182b;
    border-right: 1px solid #26314b;
}

[data-testid="stSidebar"] * {
    color: #e5eaff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero-card {
    background: linear-gradient(120deg, #202b59, #42266e);
    border: 1px solid #51458b;
    border-radius: 22px;
    padding: 48px 45px;
    margin-bottom: 32px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.2);
}

.hero-tag {
    color: #c4b5fd;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 20px;
}

.hero-card h1 {
    font-size: 42px;
    font-weight: 800;
    color: white;
    margin: 0 0 14px 0;
}

.hero-card p {
    font-size: 16px;
    line-height: 1.8;
    color: #d5d9f5;
    margin: 0;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #f5f7ff;
    margin-top: 25px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #9ba9c9;
    font-size: 13px;
    margin-bottom: 22px;
}

.metric-card {
    background: #151e34;
    border: 1px solid #293654;
    padding: 24px;
    border-radius: 17px;
    min-height: 125px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #a78bfa;
    margin-bottom: 12px;
}

.metric-label {
    font-size: 11px;
    color: #9ba9c9;
    letter-spacing: 1px;
    font-weight: 600;
}

.workspace-card {
    background: #151e34;
    border: 1px solid #293654;
    border-radius: 18px;
    padding: 25px;
    margin-top: 15px;
}

.result-card {
    background: #18233c;
    border: 1px solid #39476a;
    border-radius: 16px;
    padding: 25px;
    margin-top: 25px;
}

.result-heading {
    color: #a78bfa;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 15px;
}

.result-value {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
}

.info-card {
    background: #151e34;
    border: 1px solid #293654;
    padding: 20px;
    border-radius: 14px;
}

.stButton > button {
    background: linear-gradient(90deg, #7656e8, #9b5de5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6243d4, #8545d2);
    border: none;
    color: white;
    transform: translateY(-2px);
}

.stTextArea textarea,
.stTextInput input {
    background: #0d1528 !important;
    color: white !important;
    border: 1px solid #34415e !important;
    border-radius: 10px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #9875f5 !important;
    box-shadow: 0 0 0 1px #9875f5 !important;
}

.stProgress > div > div > div > div {
    background: #9875f5;
}

.footer {
    text-align: center;
    color: #7785a5;
    font-size: 12px;
    padding: 35px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 20px 0 25px 0;">
        <h2 style="margin-bottom:0;">🧠 NeuralLab</h2>
        <p style="color:#8999bd; font-size:11px; letter-spacing:1px;">
            AI TEXT INTELLIGENCE STUDIO
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### WORKSPACE")

    task = st.radio(
        "Select AI Task",
        [
            "Sentiment Analysis",
            "Zero-shot Classification",
            "Text Summarization",
            "Multilingual Translation"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### PLATFORM")

    st.markdown("""
    ⚡ Hugging Face Transformers

    🔥 PyTorch Engine

    💻 Local Execution
    """)

    st.divider()

    st.caption("NeuralLab v1.0")


# =========================================================
# 5. HERO SECTION
# =========================================================

st.markdown("""
<div class="hero-card">
    <div class="hero-tag">✦ AI EXPERIMENTATION WORKSPACE</div>
    <h1>Intelligence starts here.</h1>
    <p>
        Explore powerful Natural Language Processing models.<br>
        Analyze, classify and understand text using pretrained AI.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 6. DASHBOARD OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-title">Workspace Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">Your AI experimentation environment at a glance.</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">04</div>
        <div class="metric-label">AVAILABLE AI TASKS</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">02</div>
        <div class="metric-label">IMPLEMENTED PIPELINES</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">LOCAL</div>
        <div class="metric-label">EXECUTION ENVIRONMENT</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 7. AI WORKSPACE
# =========================================================

st.markdown(
    '<div class="section-title">AI Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">Select a task and provide your input to begin.</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    if task == "Sentiment Analysis":

        st.subheader("💬 Sentiment Analysis")

        st.write(
            "Determine whether a given sentence expresses a positive or negative sentiment."
        )

        user_text = st.text_area(
            "Enter your text",
            placeholder="Example: I really enjoyed learning artificial intelligence today!",
            height=150,
            key="sentiment_input"
        )

        if st.button("⚡ Execute AI Pipeline", key="sentiment_button"):

            if not user_text.strip():
                st.warning("Please enter some text first.")

            else:
                try:
                    with st.spinner("Analyzing sentiment using DistilBERT..."):

                        model = load_sentiment_model()
                        result = model(user_text)[0]

                    label = result["label"]
                    score = result["score"]

                    st.success("Analysis completed successfully!")

                    st.markdown("""
                    <div class="result-card">
                        <div class="result-heading">PREDICTION RESULT</div>
                    """, unsafe_allow_html=True)

                    st.markdown(
                        f'<div class="result-value">{label}</div>',
                        unsafe_allow_html=True
                    )

                    st.progress(float(score))

                    st.write(f"Confidence Score: **{score * 100:.2f}%**")

                    st.markdown("</div>", unsafe_allow_html=True)

                    with st.expander("Model Information"):
                        st.write("Model: DistilBERT")
                        st.write("Task: Sentiment Analysis")
                        st.write("Framework: PyTorch")
                        st.write("Library: Hugging Face Transformers")

                except Exception as e:
                    st.error("Unable to execute the sentiment model.")
                    st.code(str(e))


    elif task == "Zero-shot Classification":

        st.subheader("🎯 Zero-shot Classification")

        st.write(
            "Classify text into user-defined categories without task-specific training."
        )

        user_text = st.text_area(
            "Enter your text",
            placeholder="Example: India won the cricket world cup after an exciting final match.",
            height=130,
            key="zero_text"
        )

        categories = st.text_input(
            "Candidate Categories",
            placeholder="Sports, Politics, Technology, Education"
        )

        if st.button("⚡ Execute AI Pipeline", key="zero_button"):

            if not user_text.strip():
                st.warning("Please enter some text first.")

            elif not categories.strip():
                st.warning("Please enter at least two categories.")

            else:

                candidate_labels = [
                    item.strip()
                    for item in categories.split(",")
                    if item.strip()
                ]

                if len(candidate_labels) < 2:
                    st.warning("Enter at least two categories.")

                elif len(set(candidate_labels)) != len(candidate_labels):
                    st.warning("Please remove duplicate categories.")

                else:

                    try:
                        with st.spinner("Classifying text using DistilBART..."):

                            model = load_zero_shot_model()

                            result = model(
                                user_text,
                                candidate_labels=candidate_labels
                            )

                        st.success("Classification completed successfully!")

                        st.markdown("""
                        <div class="result-card">
                            <div class="result-heading">TOP PREDICTION</div>
                        """, unsafe_allow_html=True)

                        st.markdown(
                            f'<div class="result-value">{result["labels"][0]}</div>',
                            unsafe_allow_html=True
                        )

                        st.write(
                            f'Confidence: **{result["scores"][0] * 100:.2f}%**'
                        )

                        st.markdown("</div>", unsafe_allow_html=True)

                        st.markdown("### Category Confidence")

                        for label, score in zip(
                            result["labels"],
                            result["scores"]
                        ):

                            st.write(f"**{label}** — {score * 100:.2f}%")
                            st.progress(float(score))

                        with st.expander("Model Information"):
                            st.write("Model: DistilBART MNLI")
                            st.write("Task: Zero-shot Classification")
                            st.write("Framework: PyTorch")
                            st.write("Library: Hugging Face Transformers")

                    except Exception as e:
                        st.error("Unable to execute the classification model.")
                        st.code(str(e))


    elif task == "Text Summarization":

        st.subheader("📝 Text Summarization")

        st.write(
            "Generate a shorter version of long text while retaining its important information."
        )

        st.text_area(
            "Enter your text",
            placeholder="Paste a paragraph or article here...",
            height=160,
            key="summary_input"
        )

        st.info(
            "This pipeline is planned for the next development stage."
        )


    elif task == "Multilingual Translation":

        st.subheader("🌍 Multilingual Translation")

        st.write(
            "Translate text between multiple languages using pretrained language models."
        )

        st.text_area(
            "Enter your text",
            placeholder="Enter the text you want to translate...",
            height=130,
            key="translation_input"
        )

        st.selectbox(
            "Target Language",
            ["Hindi", "French", "Spanish", "German", "English"]
        )

        st.info(
            "This pipeline is planned for the next development stage."
        )


# =========================================================
# 8. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <p>NEURALLAB AI TEXT INTELLIGENCE STUDIO</p>
    <p>Powered by Hugging Face Transformers & PyTorch</p>
    <p>Built for learning, experimentation and innovation.</p>
</div>
""", unsafe_allow_html=True)
