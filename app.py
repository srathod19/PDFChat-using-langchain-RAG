from pdf_loader import extract_text_from_pdf
from text_processor import split_into_chunks, create_vectorstore
from rag_chain import build_qa_chain

# Step 1: Load PDF
pdf_path = "data/sample.pdf"
text = extract_text_from_pdf(pdf_path)

# Step 2: Split into chunks
chunks = split_into_chunks(text)

# Step 3: Create vectorstore
vectorstore = create_vectorstore(chunks)

# Step 4: Build QA chain
qa_chain = build_qa_chain(vectorstore)

# Step 5: Chat loop
print("📘 Chat with your PDF (type 'exit' to quit)")
while True:
    query = input("\nAsk a question: ")
    if query.lower() in ["exit", "quit"]:
        print("Goodbye 👋")
        break
    response = qa_chain.run(query)
    print("Answer:", response)
