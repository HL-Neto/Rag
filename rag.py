from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
load_dotenv()
# 1 carregar PDF
loader = PyPDFLoader(r"C:\Users\humbe\OneDrive\Documentos\genai-principles.pdf")
docs = loader.load()
# 2 dividir em chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
documents = splitter.split_documents(docs)
# 3 embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
# 4 banco vetorial
vectorstore = FAISS.from_documents(documents, embeddings)
# 5 LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)
# 6 cadeia RAG
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever()
)
# 7 perguntar
while True:
    pergunta = input("Pergunta: ")
    resposta = qa.invoke({"query": pergunta})["result"]
    print(resposta)