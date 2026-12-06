from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
from langchain_core.vectorstores import VectorStoreRetriever

df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    for i, row in df.iterrows():
        document = Document(page_content=row["Title"] + " " + row["Review"],
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id = str(i)  # Use the index as the document ID
            )  
        
    ids.append(str(i))
    documents.append(document)

vectorstore = Chroma(
              collection_name="restaurant_reviews",
              embedding_function=embeddings,
              persist_directory=db_location
          )   

if add_documents:
    vectorstore.add_documents(documents, ids=ids)

retriever = VectorStoreRetriever(vectorstore=vectorstore, search_kwargs={"k": 5})     