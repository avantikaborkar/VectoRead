import os
import warnings

# Silence the internal ONNX and telemetry warnings completely
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")
os.environ["ANONYMOUS_TELEMETRY"] = "False"

import chromadb

def query_knowledge_base(search_query, n_results=1):
    """Connects to the persistent database and searches for matching text chunks."""
    db_path = "./chroma_db"
    
    if not os.path.exists(db_path):
        print(f"Database not found at '{db_path}'. Please run ingest.py first!")
        return

    # 1. Connect to our existing database folder
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    # 2. Get our collection
    try:
        collection = chroma_client.get_collection(name="vectoread_knowledge")
    except Exception:
        print("Collection 'vectoread_knowledge' does not exist. Run ingest.py first.")
        return

    print(f"Searching database for: '{search_query}'...")
    
    # 3. Query the collection
    # Chroma handles creating basic text features automatically behind the scenes
    results = collection.query(
        query_texts=[search_query],
        n_results=n_results
    )
    
    # 4. Display what it found
    print("\n--- RETRIEVED RESULT ---")
    if results['documents'] and results['documents'][0]:
        matched_text = results['documents'][0][0]
        metadata = results['metadatas'][0][0]
        
        print(f"Source Document: {metadata['source']}")
        print(f"Chunk Index: {metadata['chunk_index']}")
        print(f"\nContent Snippet:\n{'-'*40}\n{matched_text}\n{'-'*40}")
    else:
        print("No matching documents found.")

if __name__ == "__main__":
    # Let's test it by asking something that should be in your sample text file!
    # Tip: Try using a word that isn't exactly in your document title to test its intelligence.
    query_knowledge_base("pipelines search indexing")