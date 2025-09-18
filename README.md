# 🔎 AI Research Tool 🚀

This project is a Streamlit web application that lets you:

- Input article URLs
- Scrape and process their content
- Ask natural language questions about the articles
- Get answers with sources, powered by LangChain, Hugging Face, or OpenAI
- It supports both local LLM inference and OpenAI’s API.

---

## ✨ Features

- 📰 Load up to 3 article URLs
- ✂️ Automatically split documents into chunks
- 🔍 Build a FAISS vector database for fast retrieval
- 🤖 Choose between:
    - Local backend → HuggingFace (Flan-T5 + MiniLM embeddings)
    - OpenAI backend → GPT models with OpenAI embeddings
- 📚 Answer questions with citations (sources included)

---

## ⚡ Installation

### 1. Clone the repo
```bash
git clone https://github.com/your-username/ai-research-tool.git
cd ai-research-tool
```
### 2. Install dependencies
```bash
pip install -r requirements.txt
```
### 3. Setup environment variables

Create a .env file in the root folder and add your OpenAI key (only needed if you use the OpenAI backend)
**OPENAI_API_KEY=your_api_key_here**

---

## ▶️ Usage

Run the Streamlit app:
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

---

## 🖥️ How it Works

### 1.Enter up to 3 article URLs in the sidebar

### 2.Click Process URLs → The app:
    - Downloads content with UnstructuredURLLoader
    - Splits text into chunks with RecursiveCharacterTextSplitter
    - Creates embeddings with HuggingFace or OpenAI
    - Stores them in a FAISS vector database (faiss_store.pkl)

### 3.Ask a question in the text box

### 4.The model retrieves relevant chunks and generates an answer with sources

## 🎥 Demonstration

<img width="1919" height="775" alt="Screenshot 2025-09-18 215525" src="https://github.com/user-attachments/assets/4bf937a5-59ff-4756-a250-97ee2ef2d42a" />

---

<img width="1919" height="704" alt="Screenshot 2025-09-18 215313" src="https://github.com/user-attachments/assets/954746c0-f35d-4c26-8a68-a5ff45f0b146" />
