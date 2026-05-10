from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

#Load you PDF 
loader = PyPDFLoader("Vinita_s_Resume.pdf")
documents = loader.load()

#Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")
print(chunks[0].page_content) #preview first chunk

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#free embeddings - runs locally, no api needed
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

#store chunks as vectors
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index") #save to disk

print("vector store created!")