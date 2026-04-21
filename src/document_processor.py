from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import Config

class DocumentProcessor:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def extract_text_pdf(self, file_path):
        loader = PyMuPDFLoader(str(file_path))
        doc = loader.load()
        content = "\n".join([page.page_content for page in doc])
        return content

    def process_documents(self, folder_path=Config.DOCUMENTS_DIR):
        docs_path = Path(folder_path)
        pdf_files = list(docs_path.glob("*.pdf"))
        
        if not pdf_files:
            return None

        chunks = []
        for pdf in pdf_files:
            content = self.extract_text_pdf(pdf)
            chunks.extend(self.text_splitter.split_text(content))

        if not chunks:
            return None

        vectorstore = FAISS.from_texts(chunks, embedding=self.embeddings)
        vectorstore.save_local(Config.CHUNKS_PATH)
        return vectorstore

    def load_vectorstore(self):
        if Path(Config.CHUNKS_PATH).exists():
            return FAISS.load_local(
                Config.CHUNKS_PATH, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
        return None

    def get_retriever(self, vectorstore):
        return vectorstore.as_retriever(
            search_type='mmr',
            search_kwargs={'k': 5, 'fetch_k': 10, 'lambda_mult': 0.6}
        )
