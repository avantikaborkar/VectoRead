import os
import time
import warnings
from dotenv import load_dotenv

# 1. Clean environment and suppress telemetry clutter
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")
os.environ["ANONYMOUS_TELEMETRY"] = "False"

# Load the API Key from your .env file automatically
load_dotenv()

import chromadb
from google import genai
from google.genai.errors import ClientError

def generate_grounded_answer(user_question):
    """
    RAG Pipeline: Retrieves document context from ChromaDB and 
    uses Gemini 2.5 to answer the question defensively with built-in retry logic.
    """
    db_path = "./chroma_db"
    if not os.path.exists(db_path):
        print("Database not found! Run ingest.py first.")
        return

    # 2. Query your ChromaDB collection for relevant background material
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_collection(name="vectoread_knowledge")
    
    # Bringing back 4 context windows for broader data synthesis
    results = collection.query(
        query_texts=[user_question],
        n_results=4
    )
    
    # Check if we successfully found any reference documents
    if results['documents'] and results['documents'][0]:
        # Join all retrieved chunks together so Gemini can cross-reference multiple sections
        retrieved_context = "\n\n--- Next Document Chunk ---\n\n".join(results['documents'][0])
        
        # Get unique sources safely (in case multiple chunks come from the same file)
        sources = list(set([meta['source'] for meta in results['metadatas'][0] if meta]))
        source_str = ", ".join(sources)
    else:
        print("No context found in vector database.")
        return

    print(f"[Retrieved {len(results['documents'][0])} Context Chunks from: {source_str}]")
    print("[Forwarding to Gemini for grounded synthesis...]\n")

    # 3. Initialize the official Google GenAI Client
    client = genai.Client()

    # 4. Craft a defensive system prompt (Grounded Generation updated for VectoRead)
    system_instruction = (
        "You are VectoRead, an intelligent knowledge assistant. "
        "Your task is to answer the user's question using ONLY the provided text context below. "
        "If the context does not contain the answer, say honestly: 'I cannot find that in the provided documents.' "
        "Do not make up facts or use external knowledge."
    )

    user_prompt = f"""
    CONTEXT FROM REPOSITORY:
    ------------------------
    {retrieved_context}
    ------------------------
    
    USER QUESTION: {user_question}
    
    ANSWER:
    """

    # 5. Call the model with a smart retry loop for handling 429 Rate Limits
    max_retries = 3
    retry_delay = 5  # Start with a 5-second wait

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model='gemini-1.5-flash',  # <-- Change from 2.5 to 1.5 temporarily
                contents=user_prompt,
                config={'system_instruction': system_instruction}
            )
            
            print("--- VECTOREAD ANSWER ---")
            print(response.text)
            print("-------------------------")
            return  # Success, exit the function

        except ClientError as e:
            # If hit by a Rate Limit (429), catch it and back off temporarily
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                if attempt < max_retries - 1:
                    print(f" Rate limit hit (429). Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    print("\n Error: Exceeded maximum retries for API rate limits. Please wait a minute before running again.")
            else:
                # Raise any other structural API errors immediately
                raise e

if __name__ == "__main__":
    # Test the cross-referencing question that requires multiple chunks
    query = "What features planned for Phase 3 and Phase 5 of the development timeline match the key product modules listed in the vision section?"
    generate_grounded_answer(query)