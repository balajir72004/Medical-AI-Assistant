from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


# Step 1: Load embedding model

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Step 2: Load FAISS database

vector_db = FAISS.load_local(
    "database/medical_faiss",
    embedding_model,
    allow_dangerous_deserialization=True
)


# Step 3: Load LLM

llm = OllamaLLM(
    model="llama3.1:8b"
)


# Step 4: Ask question

question = input("Ask your medical question: ")


# Step 5: Retrieve relevant documents

results = vector_db.similarity_search(
    question,
    k=3
)


# Step 6: Prepare context

context = ""

for result in results:
    context += result.page_content + "\n"


# Step 7: Create prompt

prompt = f"""
You are a medical document assistant.

Answer the question using ONLY the provided context.

If the answer is not available in the context,
say "The information is not available in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""


# Step 8: Generate answer

response = llm.invoke(prompt)


# Step 9: Display answer

print("\nAI Answer:")
print(response)