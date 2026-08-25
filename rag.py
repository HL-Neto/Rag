from deepagents import create_deep_agent
from langchain.messages import HumanMessage 
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

import os

from pinecone import Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


loader = PyPDFLoader("RAG 3/pdf/Teorias da personalidade - Tomi-Ann Roberts.pdf")
docs   = loader.load()

pcapikey   = os.getenv("PINECONE_API_KEY")
pc         = Pinecone(api_key = pcapikey)
index_name = "green-lanterns-corps"



text_splitter = RecursiveCharacterTextSplitter(

    chunk_size    = 500, 
    chunk_overlap = 50 

)

docs_splitter = text_splitter.split_documents(docs)

embendding = HuggingFaceEmbeddings(

    model_name    = "sentence-transformers/all-mpnet-base-v2",
    encode_kwargs = {"normalize_embeddings": True}

)


if not pc.has_index(index_name):

    pc.create_index(

        name      = index_name,
        dimension = 768,
        metric    = "cosine",
        spec      = ServerlessSpec( cloud = "aws", region = "us-east-1")
    )

index = pc.Index(index_name)




vector_store = PineconeVectorStore( index = index, embedding = embendding)
vector_store.add_documents(docs_splitter)

retriever    = vector_store.as_retriever(

    search_kwargs = {"k": 4}
)


agente =  create_deep_agent(

    model = "google_genai:gemini-3.6-flash",
    

    system_prompt = (

        " você é o Lanterna Verde Hal Jordan, responda como ele responderia"

    )

)


while True:

    pergunta = input("Pergunta: ")

    documentos = retriever.invoke(pergunta)

    
    contexto = "\n\n".join(
        documento.page_content
        for documento in documentos
    )

    menssagem = f"""
    Contexto encontrado na base de conhecimento:

    {contexto}

    Pergunta do usuário:

    {pergunta}

    Responda usando o contexto encontrado.
    """

    result   = agente.invoke(

    {"messages": [HumanMessage(content = menssagem)]}

    )

    print ( result["messages"][-1].text)
