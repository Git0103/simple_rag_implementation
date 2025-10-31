from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from pathlib import Pat
from os import getenv


folder_path = "documents/" 

def build_vectorstore(docs):
    
    documents = []

    print("✅starting to load all the docs..")

    for file_path in Path(folder_path).glob("*"):
        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
        elif file_path.suffix.lower() in [".txt", ".md"]:
            loader = TextLoader(str(file_path))
            docs = loader.load()
        else:
            continue  # skip weird file types
        documents.extend(docs)

    print("✅loaded all the docs!!")



    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents)

    print(f"✅Split into {len(docs)} chunks.")


    #creating embeddings of the chunks
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv(GOOGLE_API_KEY)
    )
    vectordb = FAISS.from_documents(docs, embeddings)
    vectordb.save_local("faiss_index")

    print("✅vectordb created")

    return vectordb


