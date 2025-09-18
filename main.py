import os
import streamlit as st
import pickle
import time
import torch
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain.embeddings import HuggingFaceEmbeddings,OpenAIEmbeddings
from langchain import OpenAI

load_dotenv()

st.title("AI-Research Tool  🚀")
st.sidebar.title("Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL{i+1}")
    urls.append(url)
url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store.pkl"

placeholder = st.empty()



model_name = "google/flan-t5-base"   

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name,
    device_map="cpu",           
    low_cpu_mem_usage=False,   
    torch_dtype=torch.float32  
)

pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=128, 
)


backend = st.sidebar.radio("Choose Backend:", ("Local", "OpenAI"))

if backend == "Local":
    llm = HuggingFacePipeline(pipeline=pipe)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
else:
    
    llm = OpenAI(temperature=0.9, max_tokens=500)
    embeddings = OpenAIEmbeddings()



if url_clicked:
    # Load data
    loader = UnstructuredURLLoader(urls=urls)
    placeholder.text("Data Loading...Started...✅✅✅")
    data = loader.load()

    # Split data to chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )
    placeholder.text("Text Splitter...Started...✅✅✅")
    docs = text_splitter.split_documents(data)

    # Create embeddings and save FAISS index
    vectorstore = FAISS.from_documents(docs, embeddings)
    placeholder.text("Embedding Vector Started Building...✅✅✅")
    time.sleep(2)

    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

query = placeholder.text_input("Question:")

if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vector = pickle.load(f)
            chain = RetrievalQAWithSourcesChain.from_llm(
                llm=llm, retriever=vector.as_retriever()
            )
            result = chain({"question": query}, return_only_outputs=True)

            st.header("Answer")
            st.write(result["answer"])

            # Display sources
            sources = result.get("sources", "")
            if sources:
                st.subheader("Sources:")
                sources_list = sources.split("\n")
                for source in sources_list:
                    clean_source = source.split("Content:")[0].strip()
                    st.write(clean_source)

