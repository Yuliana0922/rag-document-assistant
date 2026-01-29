# RAG Document Assistant

A Retrieval-Augmented Generation (RAG) system that lets you ask questions about PDF documents and get accurate answers powered by Claude.

## What It Does

1. **Loads PDF documents** and splits them into manageable chunks
2. **Creates embeddings** using a local HuggingFace model
3. **Stores vectors** in a ChromaDB database for fast similarity search
4. **Retrieves relevant context** when you ask a question
5. **Generates answers** using Claude, grounded in your actual documents

## Tech Stack

- **LangChain** - Orchestration framework
- **ChromaDB** - Vector database
- **HuggingFace Embeddings** - Local embedding model (all-MiniLM-L6-v2)
- **Claude API** - Answer generation
- **Python 3.12**

## Setup

1. Clone the repository
```bash
git clone https://github.com/Yuliana0922/rag-document-assistant.git
cd rag-document-assistant
```

2. Create and activate virtual environment
```bash
python -m venv venv
.\venv\Scripts\Activate  # Windows
source venv/bin/activate  # Mac/Linux
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Create a `.env` file with your Anthropic API key
```
ANTHROPIC_API_KEY=your-key-here
```

## Usage

Run the interactive assistant:
```bash
python main.py
```

On first run, provide a path to a PDF file. The system will process it and create a vector store. Then ask questions about the document.

## Project Structure
```
rag-document-assistant/
├── main.py              # Interactive interface
├── document_loader.py   # PDF loading and chunking
├── vector_store.py      # Embedding and vector storage
├── rag_chain.py         # RAG pipeline connecting retrieval to Claude
├── requirements.txt     # Dependencies
└── .env                 # API key (not committed)
```

## Example
```
$ python main.py
==================================================
RAG Document Assistant
==================================================

Ask questions about your document. Type 'quit' to exit.

Your question: What are the requirements for cross-connection control?

Answer: Based on the context provided, the requirements for cross-connection control include...
```