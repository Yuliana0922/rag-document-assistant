from rag_chain import ask_question
from document_loader import load_and_split_document
from vector_store import create_vector_store
import os


def setup_new_document(file_path):
    """Process a new document and create vector store."""
    print(f"Loading {file_path}...")
    chunks = load_and_split_document(file_path)
    print(f"Created {len(chunks)} chunks")
    
    print("Creating vector store (this may take a minute)...")
    create_vector_store(chunks)
    print("Ready!\n")


def main():
    print("=" * 50)
    print("RAG Document Assistant")
    print("=" * 50)
    
    # Check if vector store exists
    if not os.path.exists("./chroma_db"):
        print("\nNo document loaded. Please provide a PDF path.")
        file_path = input("PDF path: ").strip()
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return
        setup_new_document(file_path)
    else:
        print("\nUsing existing document database.")
        print("(Delete 'chroma_db' folder to load a new document)\n")
    
    # Interactive question loop
    print("Ask questions about your document. Type 'quit' to exit.\n")
    
    while True:
        question = input("Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        print("\nSearching and generating answer...\n")
        answer = ask_question(question)
        print(f"Answer: {answer}\n")
        print("-" * 50 + "\n")


if __name__ == "__main__":
    main()