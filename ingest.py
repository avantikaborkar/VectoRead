import os
import glob
import warnings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Silence the internal ONNX local embedding warnings cleanly
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")
import chromadb

def load_and_chunk_documents(directory_path, chunk_size=1000, chunk_overlap=200):
    """Reads all text files from a folder and applies sliding-window chunking."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    all_chunks = []
    
    # Support multiple file types for code repositories
    allowed_extensions = {".txt", ".md", ".py", ".js", ".html", ".css", ".json"}
    file_list = []
    
    # Recursively search all subfolders inside the documents directory
    for root, dirs, files in os.walk(directory_path):
        for file in files:
            if any(file.endswith(ext) for ext in allowed_extensions):
                file_list.append(os.path.join(root, file))
    
    if not file_list:
        print(f"No valid code or text files found in '{directory_path}'.")
        return []

    print(f"Found {len(file_list)} document(s)/code file(s) for ingestion.")
    
    for file_path in file_list:
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
            
        chunks = text_splitter.split_text(raw_text)
        
        for i, chunk_text in enumerate(chunks):
            chunk_data = {
                "id": f"{filename}_chunk_{i}",
                "text": chunk_text,
                "metadata": {"source": filename, "chunk_index": i}
            }
            all_chunks.append(chunk_data)
            
        print(f"  --- Processed '{filename}' -> Created {len(chunks)} chunks.")
        
    return all_chunks

def save_to_vector_db(chunks, db_path="./chroma_db"):
    """Saves the extracted text chunks safely into a persistent ChromaDB database."""
    if not chunks:
        print("No chunks available to save.")
        return

    print(f"\nInitializing Persistent Vector Database at '{db_path}'...")
    # This creates an actual folder on your hard drive to hold your vector index
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    # Create or fetch our specialized knowledge collection
    collection = chroma_client.get_or_create_collection(name="vectoread_knowledge")
    
    # Prepare flat arrays for ChromaDB's batch importer
    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    
    print(f"Indexing {len(chunks)} fragments into 'vectoread_knowledge' collection...")
    
    # Add everything to the collection
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )
    
    print("Database successfully built and saved to storage!")

if __name__ == "__main__":
    os.makedirs("documents", exist_ok=True)
    
    # 1. Pipeline: Chunk the text files
    processed_chunks = load_and_chunk_documents("documents")
    
    # 2. Pipeline: Save directly to the Vector DB
    save_to_vector_db(processed_chunks)