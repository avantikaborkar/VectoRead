import os
import warnings
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from chromadb.config import Settings

# 1. Suppress internal warnings and completely opt-out of telemetry clutter
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")
os.environ["ANONYMOUS_TELEMETRY"] = "False"

import chromadb
from google import genai

# Configure the Streamlit UI window layout
st.set_page_config(page_title="VectoRead WORKSPACE", layout="centered")

# Load and inject custom CSS from external file
try:
    with open("style.css", "r") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# Initialize the Gemini GenAI client
@st.cache_resource
def get_gemini_client():
    # Looks natively for the GEMINI_API_KEY environment variable
    return genai.Client()

def query_rag_engine(user_question):
    """
    Queries ChromaDB for local repository context and passes 
    the text fragment to Gemini 2.5 for a grounded response.
    """
    db_path = "./chroma_db"
    if not os.path.exists(db_path):
        return "Database directory not found. Please run ingestion first.", "None"
        
    # Connect to the persistent database with telemetry explicitly disabled
    chroma_client = chromadb.PersistentClient(
        path=db_path,
        settings=Settings(anonymized_telemetry=False)
    )
    
    try:
        collection = chroma_client.get_collection(name="vectoread_knowledge")
    except Exception:
        return "Collection 'VectoRead_knowledge' not found. Please run ingest.py first.", "None"
    
    # Query database for the single closest matching text chunk
    # Query database for the top 3 closest matching text chunks
    # Query database for the top 5 closest matching text chunks
    results = collection.query(query_texts=[user_question], n_results=5)
    
    if results['documents'] and results['documents'][0]:
        # Joins all retrieved chunks together safely
        retrieved_context = "\n\n---\n\n".join(results['documents'][0])
        
        # Safely extract unique source names without risking list index out of bounds
        try:
            source_list = list(set([meta['source'] for meta in results['metadatas'][0] if meta and 'source' in meta]))
            source_file = ", ".join(source_list) if source_list else "product_report.txt"
        except Exception:
            source_file = "product_report.txt"
    else:
        return "I couldn't find any relevant context documents in the database.", "None"
    

    # Get our cached Gemini client
    client = get_gemini_client()
    
    # Structural instructions ensuring the model stays grounded to local documentation
    system_instruction = (
        "You are VectoRead, an intelligent knowledge assistant. "
        "Your task is to answer the user's question using ONLY the provided text context. "
        "If the context does not contain the answer, say honestly: 'I cannot find that in the documents.' "
        "Keep your response beautifully structured, accurate, and concise. Do not use external facts."
    )

    user_prompt = f"CONTEXT FROM REPOSITORY:\n{retrieved_context}\n\nUSER QUESTION:\n{user_question}\n\nANSWER:"
    
    # Call Gemini 2.5 Flash
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=user_prompt,
        config={'system_instruction': system_instruction}
    )
    
    return response.text, source_file

#STREAMLIT UI LAYOUT
import json

HISTORY_FILE = "chat_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []

def save_history(messages):
    with open(HISTORY_FILE, "w") as f:
        json.dump(messages, f)

# Add a sidebar with a clear history button
with st.sidebar:
    st.header("Settings")
    if st.button("Clear Chat History"):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.session_state.messages = []
        st.rerun()

st.title("VectoRead Assistant")
st.caption("Intelligent localized codebase & repository knowledge engine")
st.write("---")

# Initialize a persistent chat history session state if it doesn't exist yet
if "messages" not in st.session_state:
    st.session_state.messages = load_history()

# Display previous chat messages from history on page re-runs
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "source" in message and message["source"] != "None":
            st.caption(f"*Source document referenced: {message['source']}*")

# Accept fresh user query input
if user_query := st.chat_input("Ask a question about your repository documents..."):
    # 1. Render and log user message
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # 2. Render and compute assistant response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing vector embeddings & thinking..."):
            answer, source = query_rag_engine(user_query)
            st.markdown(answer)
            if source != "None":
                st.caption(f"*Source document referenced: {source}*")
                
    # 3. Save assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": answer, "source": source})
    
    # Save the updated history to the JSON file permanently
    save_history(st.session_state.messages)