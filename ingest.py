## Convierte el PDF del BOE en una base de datos vectorial (Chroma): extrae texto, lo organiza por “secciones” 
# (artículos/disposiciones), lo parte en chunks, crea embeddings y lo guarda en ./chroma_db para que luego graph_es.py
# pueda buscar y responder.


import os
import re
import fitz
import logging
import sys
from typing import List, Dict, Optional
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

PDF_PATH = "BOE-A-2024-24099-consolidado.pdf"
CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

class LegalPDFLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List[Document]:
        logger.info(f"Opening PDF file: {self.file_path}")
        doc = fitz.open(self.file_path)
        text = ""
        total_pages = len(doc)
        for i, page in enumerate(doc):
            if i % 10 == 0:
                logger.info(f"Processing page {i+1}/{total_pages}")
            text += page.get_text()
        
        logger.info("PDF text extraction complete. Parsing structure...")
        return self._parse_text_to_documents(text)

    def _parse_text_to_documents(self, text: str) -> List[Document]:
        documents = []
        
        title_pattern = re.compile(r'(TÍTULO\s+[IVXLCDM]+\.?\s*.*?(?=(?:TÍTULO|CAPÍTULO|Artículo|$)))', re.DOTALL | re.IGNORECASE)
        chapter_pattern = re.compile(r'(CAPÍTULO\s+[IVXLCDM]+\.?\s*.*?(?=(?:CAPÍTULO|Artículo|$)))', re.DOTALL | re.IGNORECASE)
        article_pattern = re.compile(r'(Artículo\s+(\d+)\.?\s*.*?(?=(?:Artículo|$)))', re.DOTALL | re.IGNORECASE)

        
        lines = text.splitlines()
        current_title = "Preámbulo/Sin Título"
        current_chapter = "Sin Capítulo"
        
        buffer = []
        
        section_pattern = r'^(Artículo\s+\d+|Disposición\s+(?:adicional|transitoria|derogatoria|final)(?:\s+única|\s+[ivxlcdm]+|\s+\d+)?)\.?'
        
        def save_buffer(buf, title, chap):
            if not buf:
                return None
            content = "\n".join(buf)
            match = re.search(section_pattern, content, re.IGNORECASE)
            header = match.group(1) if match else "Sección extra"
            
            header = header.strip().rstrip('.')
            if header.lower().startswith("artículo"):
                header = "Artículo " + header.split()[-1]
            elif header.lower().startswith("articulo"):
                header = "Artículo " + header.split()[-1]
            elif header.lower().startswith("disposición"):
                parts = header.split()
                if len(parts) > 1:
                    header = "Disposición " + " ".join(parts[1:]).lower()
                    header = header.capitalize()
            
            return Document(
                page_content=content,
                metadata={
                    "source": "BOE-A-2024-24099",
                    "titulo": title,
                    "capitulo": chap,
                    "articulo": header
                }
            )

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if re.match(r'^TÍTULO\s+[IVXLCDM]+', line, re.IGNORECASE):
                doc = save_buffer(buffer, current_title, current_chapter)
                if doc: documents.append(doc)
                buffer = []
                current_title = line
                current_chapter = "Sin Capítulo"
            
            elif re.match(r'^CAPÍTULO\s+[IVXLCDM]+', line, re.IGNORECASE):
                doc = save_buffer(buffer, current_title, current_chapter)
                if doc: documents.append(doc)
                buffer = []
                current_chapter = line
                
            elif re.match(section_pattern, line, re.IGNORECASE):
                doc = save_buffer(buffer, current_title, current_chapter)
                if doc: documents.append(doc)
                buffer = [line]
            else:
                buffer.append(line)
        
        doc = save_buffer(buffer, current_title, current_chapter)
        if doc: documents.append(doc)

        logger.info(f"Parsed {len(documents)} articles/sections.")
        return documents

def ingest():
    logger.info("Starting ingestion process...")
    loader = LegalPDFLoader(PDF_PATH)
    raw_documents = loader.load()
    logger.info(f"Loaded {len(raw_documents)} raw article documents.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    
    documents = text_splitter.split_documents(raw_documents)
    logger.info(f"Split into {len(documents)} chunks.")

    logger.info(f"Initializing Embeddings model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device': 'cpu'})

    for doc in documents:
        art_title = doc.metadata.get('articulo', '')
        if art_title and not doc.page_content.startswith(art_title):
            doc.page_content = f"passage: {art_title}. {doc.page_content}"
        else:
            doc.page_content = f"passage: {doc.page_content}"

    logger.info(f"Indexing to ChromaDB at {CHROMA_PATH}...")
    if os.path.exists(CHROMA_PATH):
        logger.info("Existing ChromaDB found. Appending/Updating...")
        
    db = Chroma.from_documents(
        documents,
        embeddings,
        persist_directory=CHROMA_PATH
    )
    logger.info("Ingestion Complete successfully.")

if __name__ == "__main__":
    ingest()