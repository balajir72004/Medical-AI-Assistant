from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Sample text
text = [
    "Diabetes is a chronic disease.",
    "Common symptoms include increased thirst.",
    "Python is a programming language."
]

# Generate embeddings
vectors = embedding_model.embed_documents(text)

# Display output
print("Total Embeddings:", len(vectors))

for i in range(len(vectors)):
    print("\nText:", text[i])
    print("Embedding:", vectors[i][:5])