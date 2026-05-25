
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama


from langchain_community.document_loaders import PyPDFLoader

def create_vector_db(file_path):
    print(f"\n📄 Loading PDF: {file_path}")

    loader = PyPDFLoader(file_path)
    docs = loader.load()

    print(f"✅ Loaded {len(docs)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    print(f"✂️ Created {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma.from_documents(chunks, embeddings)

    return db


def ask_question(db, query):
    retriever = db.as_retriever(search_kwargs={"k": 3})

    docs = retriever.invoke(query)

    context = ""
    for doc in docs:
        context += doc.page_content + "\n"

    prompt = f"""
    Answer the question based on the context below.
    If the answer is not in the context, say "I don't know".

    Context:
    {context}

    Question:
    {query}
    """

    llm = Ollama(model="llama3.2")
    response = llm.invoke(prompt)

    return response


def main():
    print("🚀 RAG with PDF")

    file_path = input("\n📂 Enter PDF file path: ")

    db = create_vector_db(file_path)

    while True:
        query = input("\n💬 Ask a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        answer = ask_question(db, query)
        print("\n✅ Answer:", answer)


if __name__ == "__main__":
    main()