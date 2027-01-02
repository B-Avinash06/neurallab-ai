
import streamlit as st
import torch
import html
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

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
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )


@st.cache_resource(show_spinner=False)
def load_zero_shot_model():
    return pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1"
    )


@st.cache_resource(show_spinner=False)
def load_summarization_model():
    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct"
    )


@st.cache_resource(show_spinner=False)
def load_translation_model():
    name = "facebook/mbart-large-50-many-to-many-mmt"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    model.eval()
    return tokenizer, model


# =========================================================
# 3. SESSION STATE
# =========================================================

PAGES = [
    "Overview",
    "Sentiment Analysis",
    "Zero-shot Classification",
    "Text Summarization",
    "Multilingual Translation"
]

if "selected_task" not in st.session_state:
    st.session_state.selected_task = "Overview"

if "sentiment_result" not in st.session_state:
    st.session_state.sentiment_result = None

if "zero_result" not in st.session_state:
    st.session_state.zero_result = None

if "summary_result" not in st.session_state:
    st.session_state.summary_result = None

if "translation_result" not in st.session_state:
    st.session_state.translation_result = None


# =========================================================
# 4. DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #f5f7fb;
    --surface: #ffffff;
    --surface-soft: #f8f9fd;
    --border: #e8ebf2;
    --text: #172033;
    --muted: #788397;
    --accent: #6558d9;
    --accent-light: #eeecff;
    --sidebar: #111827;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1350px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid #263044;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 1rem;
}

[data-testid="stSidebar"] * {
    color: #e5eaf4;
}

.brand {
    padding: 12px 10px 28px;
}

.brand-mark {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 43px;
    height: 43px;
    border-radius: 13px;
    background: linear-gradient(135deg, #7669ed, #4b83e8);
    font-size: 21px;
    margin-bottom: 15px;
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
}

.brand-sub {
    font-size: 9px;
    letter-spacing: 1.7px;
    color: #8591a8;
    margin-top: 5px;
}

.sidebar-section {
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.7px;
    color: #8490a6;
    margin: 15px 0 12px 8px;
}

/* Navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 5px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 9px;
    padding: 9px 10px;
    transition: background 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #222d41;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size: 12px;
    font-weight: 500;
}

/* MAIN TYPOGRAPHY */

.page-kicker {
    color: var(--accent);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin-bottom: 10px;
}

.page-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(27px, 3vw, 36px);
    font-weight: 800;
    letter-spacing: -1.6px;
    color: #172033;
    line-height: 1.2;
    margin-bottom: 9px;
}

.page-description {
    color: #788397;
    font-size: 13px;
    line-height: 1.8;
    max-width: 720px;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    color: #192238;
    letter-spacing: -0.5px;
    margin: 30px 0 5px;
}

.section-description {
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 17px;
}

/* OVERVIEW HERO */

.hero {
    background: #171d32;
    border-radius: 17px;
    padding: 37px 38px;
    position: relative;
    overflow: hidden;
    margin-bottom: 28px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 50%;
    right: -80px;
    top: -120px;
    box-shadow:
        0 0 0 30px rgba(255,255,255,0.025),
        0 0 0 60px rgba(255,255,255,0.02);
}

.hero-label {
    color: #bcb4ff;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.8px;
    margin-bottom: 17px;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(29px, 4vw, 43px);
    font-weight: 800;
    letter-spacing: -1.7px;
    line-height: 1.2;
    color: white;
    margin-bottom: 13px;
}

.hero-description {
    color: #b7c0d1;
    font-size: 13px;
    line-height: 1.8;
    max-width: 610px;
}

.hero-status {
    display: inline-block;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 7px;
    padding: 7px 11px;
    margin-top: 22px;
    color: #d7d2ff;
    font-size: 10px;
    font-weight: 600;
}

/* STATISTICS */

.stat-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 19px;
    min-height: 112px;
}

.stat-label {
    color: #8490a3;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.stat-value {
    font-family: 'Manrope', sans-serif;
    color: #202b42;
    font-size: 26px;
    font-weight: 800;
    margin-top: 12px;
}

/* FEATURE CARDS */

.feature-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 21px;
    min-height: 158px;
    transition: all 0.2s ease;
}

.feature-card:hover {
    border-color: #c9c3ff;
    box-shadow: 0 7px 22px rgba(31, 39, 70, 0.05);
}

.feature-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 39px;
    height: 39px;
    border-radius: 10px;
    background: #f0efff;
    font-size: 19px;
    margin-bottom: 14px;
}

.feature-title {
    font-family: 'Manrope', sans-serif;
    font-size: 14px;
    font-weight: 800;
    color: #202a40;
    margin-bottom: 7px;
}

.feature-description {
    color: #8490a3;
    font-size: 11px;
    line-height: 1.7;
}

/* WORKSPACE HEADER */

.workspace-top {
    display: flex;
    align-items: center;
    gap: 13px;
    margin: 22px 0 24px;
}

.workspace-icon {
    width: 48px;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #eeecff;
    color: #6558d9;
    border-radius: 12px;
    font-size: 22px;
    flex-shrink: 0;
}

.workspace-name {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    color: #192238;
    letter-spacing: -0.7px;
}

.workspace-description {
    color: #7e899c;
    font-size: 11px;
    margin-top: 4px;
}

.model-pill {
    display: inline-block;
    background: #eeecff;
    color: #6558d9;
    border: 1px solid #e1ddff;
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.7px;
    margin-top: 12px;
}

/* INPUT AND OUTPUT */

.content-panel {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 22px;
}

.panel-title {
    font-family: 'Manrope', sans-serif;
    font-size: 14px;
    font-weight: 800;
    color: #202a40;
    margin-bottom: 5px;
}

.panel-description {
    color: #8a95a7;
    font-size: 11px;
    line-height: 1.6;
    margin-bottom: 17px;
}

.result-panel {
    background: #ffffff;
    border: 1px solid #dedcf8;
    border-left: 3px solid #7669e8;
    border-radius: 12px;
    padding: 22px;
    margin: 10px 0 16px;
}

.result-label {
    color: #7669e8;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 12px;
}

.result-value {
    font-family: 'Manrope', sans-serif;
    font-size: 24px;
    font-weight: 800;
    color: #202a40;
    overflow-wrap: anywhere;
}

.result-caption {
    color: #8792a4;
    font-size: 11px;
    margin-top: 8px;
}

/* FORM INPUTS */

.stTextArea textarea,
.stTextInput input {
    background: #fbfcfe !important;
    color: #202a40 !important;
    border: 1px solid #e1e5ee !important;
    border-radius: 9px !important;
    font-size: 13px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #8b80e9 !important;
    box-shadow: 0 0 0 1px #8b80e9 !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #a4adbb !important;
}

.stSelectbox > div > div {
    background: #fbfcfe !important;
    border-color: #e1e5ee !important;
    border-radius: 9px !important;
}

/* BUTTONS */

.stButton > button {
    background: #6558d9;
    color: white;
    border: 1px solid #6558d9;
    border-radius: 9px;
    min-height: 42px;
    font-size: 12px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #5145c1;
    color: white;
    border-color: #5145c1;
    box-shadow: 0 5px 14px rgba(101, 88, 217, 0.2);
}

.stDownloadButton > button {
    background: white;
    color: #6558d9;
    border: 1px solid #dcd9fa;
    border-radius: 9px;
    font-weight: 700;
}

.stDownloadButton > button:hover {
    color: #5145c1;
    border-color: #a8a0ef;
}

.stProgress > div > div > div > div {
    background: #7165df;
}

/* METRICS AND EXPANDERS */

[data-testid="stMetric"] {
    background: #f8f9fd;
    border: 1px solid #eaedf3;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stMetricLabel"] {
    color: #7c8799 !important;
    font-size: 11px !important;
}

[data-testid="stMetricValue"] {
    color: #202a40 !important;
}

div[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
}

/* FOOTER */

.footer {
    border-top: 1px solid #e4e8ef;
    padding-top: 19px;
    margin-top: 55px;
    text-align: center;
    color: #929cad;
    font-size: 10px;
    line-height: 1.9;
}

/* MOBILE */

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 27px 23px;
    }

    .hero-title {
        font-size: 30px;
    }

    .workspace-name {
        font-size: 19px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. REUSABLE COMPONENTS
# =========================================================

def page_heading(kicker, title, description):
    st.markdown(f"""
    <div class="page-kicker">{html.escape(kicker)}</div>
    <div class="page-title">{html.escape(title)}</div>
    <div class="page-description">{html.escape(description)}</div>
    """, unsafe_allow_html=True)


def workspace_header(icon, title, description, model):
    st.markdown(f"""
    <div class="workspace-top">
        <div class="workspace-icon">{icon}</div>
        <div>
            <div class="workspace-name">{html.escape(title)}</div>
            <div class="workspace-description">{html.escape(description)}</div>
            <div class="model-pill">MODEL · {html.escape(model)}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def panel_heading(title, description):
    st.markdown(f"""
    <div class="panel-title">{html.escape(title)}</div>
    <div class="panel-description">{html.escape(description)}</div>
    """, unsafe_allow_html=True)


def show_result(label, value, caption=""):
    st.markdown(f"""
    <div class="result-panel">
        <div class="result-label">{html.escape(label)}</div>
        <div class="result-value">{html.escape(str(value))}</div>
        <div class="result-caption">{html.escape(caption)}</div>
    </div>
    """, unsafe_allow_html=True)


def model_information(model, task_name):
    with st.expander("Model details"):
        st.write(f"**Model:** {model}")
        st.write(f"**Task:** {task_name}")
        st.write("**Framework:** PyTorch")
        st.write("**Library:** Hugging Face Transformers")


def footer():
    st.markdown("""
    <div class="footer">
        <strong>NEURALLAB · AI TEXT INTELLIGENCE STUDIO</strong><br>
        Built with Python, PyTorch and Hugging Face Transformers.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-mark">🧠</div>
        <div class="brand-name">NeuralLab</div>
        <div class="brand-sub">AI TEXT INTELLIGENCE STUDIO</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-section">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    current_index = PAGES.index(st.session_state.selected_task)

    task = st.radio(
        "Navigation",
        PAGES,
        index=current_index,
        label_visibility="collapsed"
    )

    st.session_state.selected_task = task

    st.markdown(
        '<div class="sidebar-section">TECHNOLOGY STACK</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        background:#1b2638;
        border:1px solid #2a374b;
        border-radius:10px;
        padding:13px;
        font-size:11px;
        line-height:2.4;
        color:#bdc7d8;">
        ⚡ &nbsp; Hugging Face<br>
        🔥 &nbsp; PyTorch<br>
        🐍 &nbsp; Python<br>
        ◈ &nbsp; Streamlit
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.caption("NEURALLAB · VERSION 1.0")
    st.caption("AI exploration workspace")


# =========================================================
# 7. OVERVIEW
# =========================================================

if task == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">NEURALLAB / AI WORKSPACE</div>
        <div class="hero-title">
            Intelligence begins<br>with language.
        </div>
        <div class="hero-description">
            A focused environment for exploring natural language
            processing with modern transformer models. Analyze,
            classify, summarize and translate text in one place.
        </div>
        <div class="hero-status">● &nbsp; FOUR AI TOOLS AVAILABLE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Your workspace</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">An overview of the tools and technologies available.</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">AI CAPABILITIES</div>
            <div class="stat-value">04</div>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">TRANSFORMER MODELS</div>
            <div class="stat-value">04</div>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">CORE FRAMEWORK</div>
            <div class="stat-value" style="font-size:23px;">PyTorch</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Explore capabilities</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">Select a workspace to start working with text.</div>',
        unsafe_allow_html=True
    )

    features = [
        (
            "💬",
            "Sentiment Analysis",
            "Detect the emotional tone of a sentence, review or paragraph."
        ),
        (
            "🎯",
            "Zero-shot Classification",
            "Classify text into categories you define without task-specific training."
        ),
        (
            "📝",
            "Text Summarization",
            "Condense long passages into concise and meaningful summaries."
        ),
        (
            "🌐",
            "Multilingual Translation",
            "Translate text between five supported languages."
        )
    ]

    columns = st.columns(2, gap="medium")

    for i, (icon, name, description) in enumerate(features):
        with columns[i % 2]:

            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <div class="feature-title">{name}</div>
                <div class="feature-description">{description}</div>
            </div>
            """, unsafe_allow_html=True)

            if st.button(
                f"Open workspace →",
                key=f"feature_{i}",
                use_container_width=True
            ):
                st.session_state.selected_task = name
                st.rerun()

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Technology behind NeuralLab</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="content-panel">
        <div class="panel-title">Powered by pretrained transformer architectures</div>
        <div class="panel-description">
            NeuralLab uses established models from the Hugging Face ecosystem.
        </div>
        <div style="font-size:12px;color:#667287;line-height:2;">
            DistilBERT &nbsp; · &nbsp; DistilBART &nbsp; · &nbsp;
            Qwen 2.5 &nbsp; · &nbsp; Facebook mBART-50
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 8. SENTIMENT ANALYSIS
# =========================================================

elif task == "Sentiment Analysis":

    page_heading(
        "NLP TOOL / 01",
        "Sentiment Analysis",
        "Understand the emotional tone of your text using a pretrained transformer model."
    )

    workspace_header(
        "💬",
        "Sentiment workspace",
        "Enter text to identify its sentiment.",
        "DISTILBERT"
    )

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:

        with st.container(border=True):

            panel_heading(
                "Input text",
                "Enter a sentence, customer review or paragraph."
            )

            user_text = st.text_area(
                "Input",
                placeholder="I absolutely love learning artificial intelligence. It is exciting and has a bright future.",
                height=220,
                key="sentiment_input",
                label_visibility="collapsed"
            )

            st.caption(f"{len(user_text.split())} words")

            if st.button(
                "Analyze sentiment →",
                key="sentiment_button",
                use_container_width=True
            ):

                if not user_text.strip():
                    st.warning("Please enter some text first.")
                else:
                    try:
                        with st.spinner("Analyzing sentiment..."):
                            model = load_sentiment_model()
                            result = model(user_text)[0]

                        st.session_state.sentiment_result = result

                    except Exception as e:
                        st.error("Unable to execute the sentiment model.")
                        st.code(str(e))

    with right:

        panel_heading(
            "Analysis output",
            "Your prediction and model confidence."
        )

        result = st.session_state.sentiment_result

        if result:

            show_result(
                "PREDICTED SENTIMENT",
                result["label"],
                "DistilBERT classification result"
            )

            st.markdown("**Model confidence**")
            st.progress(float(result["score"]))

            st.metric(
                "Confidence score",
                f'{result["score"] * 100:.2f}%'
            )

            model_information("DistilBERT", "Sentiment Analysis")

        else:
            st.info("Your analysis result will appear here after submission.")


# =========================================================
# 9. ZERO-SHOT CLASSIFICATION
# =========================================================

elif task == "Zero-shot Classification":

    page_heading(
        "NLP TOOL / 02",
        "Zero-shot Classification",
        "Organize text into your own categories without training a custom classifier."
    )

    workspace_header(
        "🎯",
        "Classification workspace",
        "Provide text and candidate labels.",
        "DISTILBART MNLI"
    )

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:

        with st.container(border=True):

            panel_heading(
                "Classification input",
                "Enter the content and the categories to evaluate."
            )

            user_text = st.text_area(
                "Input text",
                placeholder="India won the cricket world cup after an exciting final match.",
                height=160,
                key="zero_text",
                label_visibility="collapsed"
            )

            categories = st.text_input(
                "Candidate categories",
                placeholder="Sports, Politics, Technology, Education"
            )

            st.caption("Separate categories using commas.")

            if st.button(
                "Classify text →",
                key="zero_button",
                use_container_width=True
            ):

                if not user_text.strip():
                    st.warning("Please enter some text first.")

                elif not categories.strip():
                    st.warning("Please enter at least two categories.")

                else:

                    labels = [
                        item.strip()
                        for item in categories.split(",")
                        if item.strip()
                    ]

                    if len(labels) < 2:
                        st.warning("Enter at least two categories.")

                    elif len(set(labels)) != len(labels):
                        st.warning("Please remove duplicate categories.")

                    else:
                        try:
                            with st.spinner("Classifying text..."):
                                model = load_zero_shot_model()

                                result = model(
                                    user_text,
                                    candidate_labels=labels
                                )

                            st.session_state.zero_result = result

                        except Exception as e:
                            st.error("Unable to execute the classification model.")
                            st.code(str(e))

    with right:

        panel_heading(
            "Classification output",
            "Categories ranked by model confidence."
        )

        result = st.session_state.zero_result

        if result:

            show_result(
                "TOP PREDICTION",
                result["labels"][0],
                "Highest scoring category"
            )

            st.metric(
                "Top confidence",
                f'{result["scores"][0] * 100:.2f}%'
            )

            st.markdown("**All category scores**")

            for label, score in zip(result["labels"], result["scores"]):
                st.write(f"**{label}**")
                st.progress(float(score))
                st.caption(f"{score * 100:.2f}%")

            model_information(
                "DistilBART MNLI",
                "Zero-shot Classification"
            )

        else:
            st.info("Classification results will appear here.")


# =========================================================
# 10. TEXT SUMMARIZATION
# =========================================================

elif task == "Text Summarization":

    page_heading(
        "NLP TOOL / 03",
        "Text Summarization",
        "Convert lengthy information into concise summaries while preserving important ideas."
    )

    workspace_header(
        "📝",
        "Summarization workspace",
        "Paste your source content below.",
        "QWEN 2.5 · 0.5B"
    )

    with st.container(border=True):

        panel_heading(
            "Source content",
            "Paste an article, paragraph or document excerpt."
        )

        user_text = st.text_area(
            "Source text",
            placeholder="Paste your content here. NeuralLab will generate a concise summary...",
            height=250,
            key="summary_input",
            label_visibility="collapsed"
        )

        st.caption(f"{len(user_text.split())} words")

        if st.button(
            "Generate summary →",
            key="summary_button",
            use_container_width=True
        ):

            if not user_text.strip():
                st.warning("Please enter some text first.")

            elif len(user_text.split()) < 30:
                st.warning("Please enter a longer text (at least 30 words).")

            else:
                try:
                    with st.spinner("Generating your summary..."):

                        model = load_summarization_model()

                        messages = [
                            {
                                "role": "system",
                                "content": (
                                    "You are an expert text summarizer. "
                                    "Summarize the provided text clearly and "
                                    "concisely. Preserve all important information "
                                    "and do not introduce facts that are not present."
                                )
                            },
                            {
                                "role": "user",
                                "content": f"Summarize this text:\n\n{user_text}"
                            }
                        ]

                        result = model(
                            messages,
                            max_new_tokens=150,
                            do_sample=False
                        )

                        generated = result[0]["generated_text"]

                        if isinstance(generated, list):
                            summary = generated[-1]["content"]
                        else:
                            summary = generated

                    st.session_state.summary_result = summary

                except Exception as e:
                    st.error("Unable to generate the summary.")
                    st.code(str(e))

    summary = st.session_state.summary_result

    if summary:

        st.markdown(
            '<div class="section-title">Generated summary</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">Your condensed content is ready.</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):
            st.markdown("**AI SUMMARY**")
            st.write(summary)

            st.download_button(
                "Download summary ↓",
                data=summary,
                file_name="neurallab_summary.txt",
                mime="text/plain",
                use_container_width=True
            )

        model_information(
            "Qwen2.5-0.5B-Instruct",
            "Text Summarization"
        )


# =========================================================
# 11. MULTILINGUAL TRANSLATION
# =========================================================

elif task == "Multilingual Translation":

    page_heading(
        "NLP TOOL / 04",
        "Multilingual Translation",
        "Translate content between supported languages using a multilingual transformer."
    )

    workspace_header(
        "🌐",
        "Translation workspace",
        "Choose your languages and enter the content.",
        "FACEBOOK MBART-50"
    )

    language_codes = {
        "English": "en_XX",
        "Hindi": "hi_IN",
        "French": "fr_XX",
        "Spanish": "es_XX",
        "German": "de_DE"
    }

    with st.container(border=True):

        panel_heading(
            "Language configuration",
            "Select the original language and the destination language."
        )

        col1, col2 = st.columns(2)

        with col1:
            source_language = st.selectbox(
                "Translate from",
                list(language_codes.keys()),
                index=0,
                key="source_language"
            )

        with col2:
            target_language = st.selectbox(
                "Translate to",
                list(language_codes.keys()),
                index=1,
                key="target_language"
            )

        st.markdown("---")

        panel_heading(
            "Source text",
            "Enter the text you want to translate."
        )

        user_text = st.text_area(
            "Translation input",
            placeholder="Enter your text here...",
            height=180,
            key="translation_input",
            label_visibility="collapsed"
        )

        if st.button(
            "Translate text →",
            key="translation_button",
            use_container_width=True
        ):

            if not user_text.strip():
                st.warning("Please enter some text first.")

            elif source_language == target_language:
                st.warning("Please select two different languages.")

            else:
                try:
                    with st.spinner("Translating your content..."):

                        tokenizer, model = load_translation_model()

                        tokenizer.src_lang = language_codes[source_language]

                        inputs = tokenizer(
                            user_text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=512
                        )

                        target_token_id = tokenizer.convert_tokens_to_ids(
                            language_codes[target_language]
                        )

                        with torch.no_grad():
                            translated_tokens = model.generate(
                                **inputs,
                                forced_bos_token_id=target_token_id,
                                max_new_tokens=150
                            )

                        translation = tokenizer.batch_decode(
                            translated_tokens,
                            skip_special_tokens=True
                        )[0]

                    st.session_state.translation_result = translation

                except Exception as e:
                    st.error("Unable to translate the text.")
                    st.code(str(e))

    translation = st.session_state.translation_result

    if translation:

        st.markdown(
            '<div class="section-title">Translation result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">Your translated content is ready.</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            st.markdown("**TRANSLATED TEXT**")
            st.write(translation)

            st.download_button(
                "Download translation ↓",
                data=translation,
                file_name="neurallab_translation.txt",
                mime="text/plain",
                use_container_width=True
            )

        model_information(
            "Facebook mBART-50",
            "Multilingual Translation"
        )


# =========================================================
# 12. FOOTER
# =========================================================

footer()
