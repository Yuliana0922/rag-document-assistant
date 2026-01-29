from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from vector_store import load_vector_store
load_dotenv()
model = ChatAnthropic(model="claude-haiku-4-5-20251001")
def ask_question(question):
    vector_store = load_vector_store()
    relevant_chunks = vector_store.similarity_search(question, k=5)
    context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
    prompt = f"""Base on the following context, answer the question. If the answer cannot be found in the context, say "I don't have enough information to answer that."
    Context: {context}
    question: {question}
    Answer: """
    response = model.invoke(prompt)
    return response.content

if __name__ == "__main__":
    print("RAG Document assistant")
    print("-" * 40)
    
    test_question= "What are the requirements for cross-connection control?"
    print(f"Question: {test_question}\n")
    answer = ask_question (test_question)
    print(f"Answer: {answer}")

   

    