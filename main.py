from langchain_groq.chat_models import ChatGroq
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

load_dotenv()
llm = ChatGroq(
    model="llama3-8b-8192",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

loader = TextLoader("coffee_menu.txt", encoding="utf-8")
docs = loader.load()

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(
    docs, embedding=embeddings, persist_directory="chroma_db")

retriever = vectorstore.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

while True:
    query = input("Customer : ")
    result = qa_chain({"query": query})
    print("Salesman:", result["result"])

# {"role": "system", "content": "You are a helpful assisstant."},
# {"role": "user", "content": "Hi! AI, How are you today?."},
# {"role": "assisstant", "content": "I'm great thank you. How can I assisst you"},
# {"role": "user", "content": "I would like to understand vector databases."}
