# Client Remediation Analytics RAG Chatbot (Gemini-Powered)

A state-of-the-art Retrieval-Augmented Generation (RAG) chatbot designed for Client Remediation Analytics teams, powered by **Google Gemini** and **HuggingFace embeddings**. This chatbot processes your remediation documents and provides context-aware, intelligent answers without OpenAI subscription limits.

---

## Features

- Multi-format document upload: **PDF, DOCX, TXT, JSON, XLSX**
- Intelligent text chunking for effective retrieval
- Semantic search with **FAISS** vector similarity
- AI responses powered by **Google Gemini Pro**
- FREE embeddings with HuggingFace sentence transformers
- Source attribution with responses citing document names and types
- Interactive Streamlit web interface with chat and document management

---

## Prerequisites

- Python 3.8 or higher
- Google Gemini API Key ([Get your API key here](https://makersuite.google.com/app/apikey))
- Git (optional, for version control)

---

## Installation and Setup

### 1. Clone the repository

git clone https://github.com/yourusername/remediation-gemini-chatbot.git
cd remediation-gemini-chatbot

text

### 2. Install dependencies

pip install -r requirements-gemini.txt

text

### 3. Run locally (optional)

streamlit run app-gemini.py

text

Open `http://localhost:8501` in your browser.

---

## Deployment on Streamlit Cloud (Recommended)

1. Push the repository to GitHub (including `app-gemini.py` and `requirements-gemini.txt`).

2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub.

3. Click **New app**, select your repo, and set **Main file path** to `app-gemini.py`.

4. Click **Deploy!**

5. After deployment, enter your **Google Gemini API Key** in the sidebar to start chatting.

---

## Using the Chatbot

- Upload your remediation documents (any supported format).
- Ask questions about common issues, compliance violations, resolution timelines, and more.
- Responses include document source details for traceability.
- Clear chat and upload/remove documents anytime.

---

## Gemini API Key

- Visit [Google AI Studio API Key page](https://makersuite.google.com/app/apikey).
- Create and copy your secret API key.
- Keep it confidential and never share publicly.

---

## Advantages of Gemini-Powered Chatbot

- Uses your **Google Gemini** subscription — no need for OpenAI plan.
- FREE embeddings via HuggingFace.
- Avoids quota/exceeded usage errors common with other services.
- Fast, context-rich natural language answers tailored to your documents.

---

## Troubleshooting

- Check your Gemini API key if responses fail.
- Ensure documents are in supported formats.
- Monitor token usage if you expand chunk size.
- Restart the app if unexpected errors occur.

---

## Contributing

Feel free to fork and submit pull requests for improvements or new features.

---

## License

MIT License

---

## Acknowledgments

- Built with [Streamlit](https://streamlit.io)
- Powered by [LangChain](https://langchain.com)
- Embeddings from [HuggingFace](https://huggingface.co)
- AI model by [Google Gemini](https://makersuite.google.com)
