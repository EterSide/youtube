import os
import chromadb
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils import extract_video_id

# Initialize ChromaDB Client
# It will store data persistently in the 'chroma_data' folder
chroma_client = chromadb.PersistentClient(path="./chroma_data")

# Initialize Local Embedder (Sentence Transformers)
# 'all-MiniLM-L6-v2' is small, fast, and works reasonably well for English/General.
# For Korean, 'jhgan/ko-sroberta-multitask' is a good alternative, but we'll stick to a fast default or let users swap.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

# Text Splitter settings
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    length_function=len,
    is_separator_regex=False,
)

def process_and_store_transcript(video_id: str, transcript: str):
    """
    Splits the transcript into chunks, embeds them, and stores them in ChromaDB.
    Returns the collection name.
    """
    collection_name = f"yt_{video_id}"
    
    # Check if collection already exists to avoid re-processing
    existing_collections = [c.name for c in chroma_client.list_collections()]
    if collection_name in existing_collections:
        return collection_name

    # Create new collection
    collection = chroma_client.create_collection(name=collection_name)
    
    # Split the transcript
    chunks = text_splitter.split_text(transcript)
    
    # Prepare data for Chroma
    documents = []
    metadatas = []
    ids = []
    
    for i, chunk in enumerate(chunks):
        documents.append(chunk)
        metadatas.append({"video_id": video_id, "chunk_index": i})
        ids.append(f"{video_id}_chunk_{i}")
        
    # Generate embeddings and add to collection
    # Chroma handles the embedding if we pass an embedding function, or we can compute them directly.
    # We will compute them using Langchain's HuggingFace wrapper and add them.
    embeddings = embedder.embed_documents(documents)
    
    collection.add(
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    return collection_name


def retrieve_relevant_chunks(video_id: str, query: str, top_k: int = 4) -> str:
    """
    Searches the relevant chunks for a given video based on the user's query.
    Returns a concatenated string of the relevant chunks.
    """
    collection_name = f"yt_{video_id}"
    
    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception:
        return "" # Collection not found
        
    query_embedding = embedder.embed_query(query)
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    if not results["documents"] or not results["documents"][0]:
         return ""
         
    retrieved_docs = results["documents"][0]
    
    # Combine retrieved chunks into a single context string
    context = "\n\n---\n\n".join(retrieved_docs)
    return context
