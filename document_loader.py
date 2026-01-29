# Importing libraries
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split_document(file_path):

    # Create a loader for the PDF
    loader = PyPDFLoader(file_path)
    
    # Load the document (returns a list of pages)
    documents = loader.load()
    
    # Create a text splitter
    # chunk_size = how many characters per chunk
    # chunk_overlap = how many characters overlap between chunks (helps maintain context)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    # Split the documents into chunks
    chunks = splitter.split_documents(documents)
    
    return chunks


# This block only runs if you execute this file directly
# It won't run if you import this file from another file
if __name__ == "__main__":
    # Test with a sample file
    test_path = "test_waterway.pdf"  
    chunks = load_and_split_document(test_path)
    print(f"Created {len(chunks)} chunks")