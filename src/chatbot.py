from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

import os

print("Current Working Directory:", os.getcwd())

vector_db = FAISS.load_local(
    "src/vector_db",
    embeddings,
    allow_dangerous_deserialization=True
)

llm = OllamaLLM(
    model="llama3.2"
)

def ask_question(question):

    results = vector_db.similarity_search(question, k=3)

    print("\n========== Retrieved Chunks ==========\n")

    for i, doc in enumerate(results):
        print(f"\n----- Chunk {i+1} -----")
        print(doc.page_content)

    print("\n=====================================\n")

    context = "\n\n".join([doc.page_content for doc in results])
    prompt = f"""
    
You are a helpful textile assistant.

Answer only from the context below.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response 

