import os
from fastmcp import FastMCP
from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "rag_mcp"
DATA_DIR = "./data"
LLAMA_CLOUD_API_KEY = os.environ.get("LLAMA_CLOUD_API_KEY", "")

mcp = FastMCP("RAG Server")


def init_chroma(): 
    import chromadb  # Local import so server startup doesn't fail on dependency issues
    client = chromadb.PersistentClient(path=PERSISTENT_DIRECTORY)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return collection


def get_chroma_client():
    import chromadb  # Local import so server startup doesn't fail on dependency issues
    return chromadb.PersistentClient(path=PERSISTENT_DIRECTORY)

@mcp.tool
def ingest_data_dir():
    """initialize the chromadb client and collection so that the user can query them later"""
    try:
        from llama_cloud_services import LlamaParse
        from llama_index import SimpleDirectoryReader
    except Exception as e:
        raise RuntimeError(
            "Failed to import ingestion dependencies. "
            f"Underlying error: {type(e).__name__}: {e}"
        ) from e
    
    chroma_client = get_chroma_client()
    chroma_client.delete_collection(name=COLLECTION_NAME)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    
    if not LLAMA_CLOUD_API_KEY.strip():
        raise RuntimeError(
            "LLAMA_CLOUD_API_KEY is missing. Add your API key to the project `.env` "
            "and restart the MCP server."
        )

    parser = LlamaParse(api_key=LLAMA_CLOUD_API_KEY, result_type="text")
    
    file_extractor = {".pdf": parser}
    
    documents = SimpleDirectoryReader(DATA_DIR, file_extractor= file_extractor).load_data()

    for doc in documents:
        collection.add(
            documents=[doc.text],
            metadatas=[doc.metadata],
            ids=[doc.doc_id]
        )

    final_count = collection.count()
    return f"Ingested {final_count} documents"

@mcp.tool
def query_document(query: str, n_results: int = 2) -> str:
    """
    Query the vector database for document similar to query.
    """
    chroma_client = get_chroma_client()
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["distances", "documents", "metadatas"]
    )
    
    if len(results["documents"]) == 0 or not results["documents"][0]:
        return "No results found"
    
    formatted_results = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(documents)
    distances = results["distances"][0] if results["distances"] else [0.0] * len(documents)
    
    for i, (doc, metadata,distance) in enumerate(zip(documents, metadatas, distances)):
        result_text = f"\n---Result{i+1}---\n"
        result_text += f"Content: {doc}\n"
        result_text += f"Source\: {metadata.get('file_name','Unknown')}\n"
        result_text += f"Similarity Score: {1 - distance:.3f}\n"
        formatted_results.append(result_text)
       
    response = f"Found{len(documents)} relevant documents for query: '{query}'\n"
    response += "\n".join(formatted_results)
    
    return response

@mcp.tool
def get_db_status()-> str:
    """
    Get the status of the vector database.
    """
    chroma_client = get_chroma_client()
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    count = collection.count()
    return f"Database status: {count} socuments ingested"
  


if __name__ == "__main__":
    init_chroma()
    mcp.run("stdio")