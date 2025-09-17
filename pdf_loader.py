import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
# Path to folder with PDFs
pdf_folder = "data"   # replace with your folder path

all_docs = []

# Loop through all PDFs in the folder
for file_name in os.listdir(pdf_folder):
    if file_name.endswith(".pdf"):
        file_path = os.path.join(pdf_folder, file_name)
        print(f"Loading {file_name}...")

        # Load PDF
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        all_docs.extend(docs)

print(f"\nTotal Documents Loaded: {len(all_docs)}")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,   # size of each chunk
    chunk_overlap=500, # overlap between chunks
    length_function=len
)

chunks = text_splitter.split_documents(all_docs)

print(f"Total Chunks: {len(chunks)}")

# Example: print first 2 chunks
for i, chunk in enumerate(chunks[:2]):
    print(f"\n--- Chunk {i+1} ---\n")
    print(chunk.page_content[:300])  # preview first 300 chars

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 4. Store in ChromaDB
persist_directory = "chroma_db"  # folder where Chroma will save data
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_directory
)
vectorstore.persist()
print(f"✅ ChromaDB successfully created at: {persist_directory}")

# ========== STEP 4: Retrieval + QA ==========
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# ========== STEP 5: Ask Questions ==========
while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break

    result = qa_chain.invoke({"query": query})
    print("\n🤖 Answer:", result["result"])

    # Show which document chunks were used
    print("\n📖 Sources:")
    for doc in result["source_documents"]:
        print(f"- {doc.metadata.get('source', 'Unknown')} (Page {doc.metadata.get('page', 'N/A')})")