
# 🧠 NeuralLab – AI Text Intelligence Studio

NeuralLab is an interactive AI-powered text intelligence platform built using **Streamlit** and **Hugging Face Transformers**. It demonstrates multiple Natural Language Processing (NLP) tasks through a simple and user-friendly interface.

The application uses pre-trained transformer models to analyze, classify, summarize, and translate text.

## 🚀 Features

### 1. Sentiment Analysis
- Identifies whether a given text expresses positive or negative sentiment.
- Uses a DistilBERT fine-tuned model.
- Displays the predicted sentiment.

### 2. Zero-Shot Classification
- Classifies text into user-defined categories.
- Does not require task-specific training for new categories.
- Uses a DistilBART MNLI model.

### 3. Text Summarization
- Generates concise summaries from longer text.
- Uses the Qwen 2.5 0.5B Instruct model.

### 4. Multilingual Translation
- Translates text between supported languages.
- Supports English, Hindi, French, Spanish, and German.
- Uses the mBART-50 multilingual model.

## 🛠️ Technologies Used

- Python
- Streamlit
- Hugging Face Transformers
- PyTorch
- DistilBERT
- DistilBART
- Qwen 2.5
- mBART-50

## 📂 Project Structure

```text
neurallab-ai/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/B-Avinash06/neurallab-ai.git
cd neurallab-ai
```

### 2. Create and activate the environment

```bash
conda create -n neurallab python=3.11 -y
conda activate neurallab
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🤖 AI Models Used

| Feature | Model |
|---|---|
| Sentiment Analysis | DistilBERT |
| Zero-Shot Classification | DistilBART MNLI |
| Text Summarization | Qwen 2.5 0.5B Instruct |
| Translation | mBART-50 |

## 📸 Application Screenshots

Screenshots of the NeuralLab interface and its NLP features will be added here.

## 🎯 Project Objectives

- Explore practical applications of Natural Language Processing.
- Understand how pre-trained transformer models perform NLP tasks.
- Integrate Hugging Face pipelines into a Streamlit application.
- Build an interactive AI demonstration platform.

## 🔮 Future Enhancements

- Named Entity Recognition (NER)
- Question Answering
- Text Generation
- Downloadable analysis results
- Improved multilingual support

## 👨‍💻 Developer

**B. Avinash**

AI & Machine Learning Project

---

⭐ If you find this project interesting, consider giving the repository a star!
