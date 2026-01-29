from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def create_vector_store(chunks, persist_directory="./chroma_db"):
    """
    Create a vector store from document chunks.
    
    Args:
        chunks: List of document chunks from the loader
        persist_directory: Where to save the database locally
        
    Returns:
        A Chroma vector store
    """
    # Create the embeddings model
    # This downloads a small model (~90MB) the first time you run it
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    # Create the vector store from your chunks
    # This embeds all chunks and stores them
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    return vector_store


def load_vector_store(persist_directory="./chroma_db"):
    """
    Load an existing vector store from disk.
    
    Args:
        persist_directory: Where the database is saved
        
    Returns:
        A Chroma vector store
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    return vector_store


if __name__ == "__main__":
    # Test: create vector store from our document
    from document_loader import load_and_split_document
    
    print("Loading and splitting document...")
    chunks = load_and_split_document("test_waterway.pdf")
    print(f"Created {len(chunks)} chunks")
    
    print("Creating vector store (this may take a minute)...")
    vector_store = create_vector_store(chunks)
    print("Vector store created!")
    
    # Test a search
    print("\nTesting search for 'water'...")
    results = vector_store.similarity_search("What are the requirements for water systems?", k=3)
    print(f"Found {len(results)} relevant chunks")
    print(f"Top result preview: {results[0].page_content[:200]}...")