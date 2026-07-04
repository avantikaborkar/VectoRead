# VectoRead - Localized Repository Knowledge Assistant

VectoRead is a localized Retrieval-Augmented Generation (RAG) assistant that recursively ingests entire code repositories and documentation, enabling developers to privately query and converse with their codebase.

## 🚀 Features
- **Intelligent Ingestion:** Automatically scans and chunks multiple file types (`.py`, `.js`, `.md`, `.txt`, `.html`, `.css`, `.json`) across nested directories.
- **Semantic Search:** Uses LangChain's recursive text splitters and ChromaDB for persistent, highly accurate vector search.
- **Grounded AI Generation:** Leverages Google's Gemini Flash models with strict system guardrails to prevent AI hallucinations and ensure answers are rooted exclusively in the provided documents.
- **Modern UI:** Built with Streamlit, featuring a responsive glassmorphic aesthetic and persistent chat history.

## 🛠️ Tech Stack
- **Python**
- **Streamlit**
- **ChromaDB**
- **Google GenAI SDK (Gemini API)**
- **LangChain**

## 💻 Setup Instructions

1. Clone this repository.
2. Create a virtual environment and install the required packages:
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and add your Google API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
4. Place the code or documentation you want the assistant to learn into the `documents/` folder.
5. Build the vector database by running:
   ```bash
   python ingest.py
   ```
6. Launch the Streamlit web application:
   ```bash
   streamlit run app.py
   ```
