from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS


# Step 1: Read PDF

pdf_path = "documents/Medical Guidelines.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:

    page_text = page.extract_text()

    if page_text:
        text = text + page_text + "\n"


# Step 2: Split text into chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)


# Step 3: Load embedding model

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Step 4: Create FAISS database

vector_db = FAISS.from_texts(
    chunks,
    embedding_model
)


# Step 5: Save database

vector_db.save_local("database/medical_faiss")


print("FAISS database created successfully!")


# Step 6: Test similarity search

question = "What are the symptoms of diabetes?"

results = vector_db.similarity_search(question, k=2)


print("\nRelevant Information:")

for result in results:

    print(result.page_content)
    print("----------------------")
    