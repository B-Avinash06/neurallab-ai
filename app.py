
import streamlit as st
from transformers import pipeline
import time

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NeuralLab | AI Text Intelligence",
    page_icon="🧠",
    layout="wide"
)


# ==================================================
# 2. MODEL LOADER
# ==================================================

@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    return pipeline(
        task="sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        framework="pt"
    )


# ==================================================
# 3. CUSTOM CSS STYLING
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #0b1020;
    color: #f8fafc;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Hero section */
.hero {
    background: linear-gradient(135deg, #202b52, #38265f);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    color: #ffffff !important;
}

.hero p {
    color: #cbd5e1 !important;
    font-size: 17px;
}

/* Text area */
.stTextArea textarea {
    background-color: #151e35 !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
    border-radius: 10px !important;
    caret-color: #a78bfa !important;
}

/* Text input */
.stTextInput input {
    background-color: #151e35 !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
    caret-color: #a78bfa !important;
}

/* Placeholder */
.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

/* Labels */
.stTextArea label,
.stTextInput label,
.stSelectbox label {
    color: #e2e8f0 !important;
}

/* Dropdown */
div[data-baseweb="select"] {
    background-color: #151e35 !important;
}

div[data-baseweb="select"] * {
    color: #ffffff !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #151e35;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #293653;
}

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, #6366f1, #9333ea);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 12px;
}

.stButton button:hover {
    border: 1px solid #a78bfa;
}

/* General text */
.stMarkdown,
.stCaption {
    color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🧠 NeuralLab")
st.sidebar.caption("AI Text Intelligence Studio")

task = st.sidebar.selectbox(
    "Select an AI task",
    [
        "Sentiment Analysis",
        "Zero-shot Classification",
        "Text Summarization",
        "Multilingual Translation"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Powered by Hugging Face Transformers"
)


# ==================================================
# 5. MAIN HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>NeuralLab</h1>
    <p>Explore. Experiment. Understand AI.</p>
    <p>
        Experiment with pretrained Transformer models
        through a unified NLP workspace.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 6. DASHBOARD METRICS
# ==================================================

col1, col2, col3 = st.columns(3)

col1.metric("AI Tasks", "04")
col2.metric("Model Framework", "Transformers")
col3.metric("Execution", "Local")

st.divider()


# ==================================================
# 7. NLP TASK INTERFACE
# ==================================================

st.subheader(f"🔬 {task}")

text_input = st.text_area(
    "Enter your text",
    placeholder="Type or paste your text here...",
    height=180
)


# ==================================================
# 8. TASK-SPECIFIC INPUTS
# ==================================================

labels = ""

if task == "Zero-shot Classification":

    labels = st.text_input(
        "Enter categories separated by commas",
        placeholder="Technology, Sports, Education"
    )

elif task == "Multilingual Translation":

    st.caption(
        "Translation powered by the mBART-50 model."
    )


# ==================================================
# 9. RUN NLP PIPELINE
# ==================================================

if st.button("🚀 Run Pipeline", use_container_width=True):

    if not text_input.strip():

        st.warning("Please enter some text first.")

    elif task == "Sentiment Analysis":

        try:

            with st.spinner("Loading model and analyzing text..."):

                model = load_sentiment_model()

                start_time = time.time()

                result = model(text_input)

                end_time = time.time()

                prediction = result[0]["label"]
                confidence = result[0]["score"]

                inference_time = end_time - start_time

            st.divider()

            st.subheader("📊 Inference Report")

            if prediction == "POSITIVE":

                st.success("Prediction: POSITIVE 😊")

            else:

                st.error("Prediction: NEGATIVE 😞")

            col1, col2 = st.columns(2)

            col1.metric(
                "Confidence Score",
                f"{confidence * 100:.2f}%"
            )

            col2.metric(
                "Inference Time",
                f"{inference_time:.2f} seconds"
            )

            st.write("Model Confidence")

            st.progress(confidence)

            with st.expander("🔍 Model Information"):

                st.write("**Task:** Sentiment Analysis")

                st.write("**Architecture:** DistilBERT")

                st.write("**Framework:** Hugging Face Transformers")

                st.write(
                    "**Model:** distilbert/distilbert-base-uncased-finetuned-sst-2-english"
                )

                st.write("**Execution:** PyTorch")

        except Exception as e:

            st.error("Unable to load or execute the AI model.")

            st.write("Error details:")

            st.code(str(e))

            st.info(
                "Check your internet connection and model download status."
            )

    elif task == "Zero-shot Classification":

        st.info(
            "Zero-shot Classification pipeline is coming soon!"
        )

    elif task == "Text Summarization":

        st.info(
            "Text Summarization pipeline is coming soon!"
        )

    elif task == "Multilingual Translation":

        st.info(
            "mBART-50 Translation pipeline is coming soon!"
        )


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "NeuralLab | AI Text Intelligence Studio | "
    "Built with Python, Streamlit and Hugging Face Transformers"
)
