# Convierte los PDFs del BOE listados en sources.json en una base vectorial
# (Chroma local o Supabase, según VECTOR_BACKEND; ver vectorstore.py).
# Cada fragmento lleva metadatos de norma, ámbito y vigencia para que graph_es.py
# pueda filtrar por trámite (extranjería / homologación) y por fecha.
#
# Uso:
#   python ingest.py            -> indexa todas las normas (sustituye las ya indexadas)
#   python ingest.py --reset    -> borra la colección completa y la recrea
#   python ingest.py --only RD_1074_2026

import argparse
import json
import logging
import os
import re
import sys
from typing import Dict, List, Optional

import pymupdf

try:  # carga .env si existe (VECTOR_BACKEND, DATABASE_URL, EMBEDDINGS_PROVIDER...)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

SOURCES_PATH = os.getenv("SOURCES_PATH", "./sources.json")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

ORDINALES = (
    "única|primera|segunda|tercera|cuarta|quinta|sexta|séptima|octava|novena|décima|"
    "undécima|duodécima|decimotercera|decimocuarta|decimoquinta|decimosexta|"
    "decimoséptima|decimoctava|decimonovena|vigésima(?:\\s+\\w+)?"
)

# Encabezados reales: empiezan en MAYÚSCULA y terminan con punto ("Artículo 12. Título").
# Las referencias dentro del texto ("...según el artículo 33.") van en minúscula y se ignoran.
ARTICLE_RE = re.compile(r"^Artículo\s+(\d+|único)(?:\s+(bis|ter|quater))?\.(?:\s|$)")
DISPOSITION_RE = re.compile(
    rf"^Disposición\s+(adicional|transitoria|derogatoria|final)\s+({ORDINALES})\.(?:\s|$)"
)
ANNEX_RE = re.compile(r"^(ANEXO|Anexo)(\s+[IVXLC\d]+)?\.?(?:\s|$)")
TITLE_RE = re.compile(r"^TÍTULO\s+(PRELIMINAR|[IVXLCDM]+)\b")
CHAPTER_RE = re.compile(r"^CAPÍTULO\s+([IVXLCDM]+|ÚNICO|PRELIMINAR)\b")
SECTION_RE = re.compile(r"^Sección\s+\d+\.ª")
# Líneas del índice ("Artículo 4. Requisitos . . . . . 15") y cabeceras/pies de página del BOE
TOC_RE = re.compile(r"(\.\s){3,}")
NOISE_RE = re.compile(
    r"^(BOLETÍN OFICIAL DEL ESTADO|LEGISLACIÓN CONSOLIDADA|Página \d+|Verificable en|https?://)",
    re.IGNORECASE,
)


def load_sources(path: str = SOURCES_PATH) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["sources"]


def section_label(line: str) -> Optional[str]:
    """Devuelve la etiqueta normalizada si la línea abre una sección, o None."""
    m = ARTICLE_RE.match(line)
    if m:
        return f"Artículo {m.group(1)}" + (f" {m.group(2)}" if m.group(2) else "")
    m = DISPOSITION_RE.match(line)
    if m:
        return f"Disposición {m.group(1)} {m.group(2)}"
    m = ANNEX_RE.match(line)
    if m:
        return "Anexo" + (m.group(2) or "")
    return None


def parse_text(text: str, source: Dict) -> List[Document]:
    documents: List[Document] = []
    current_title, current_chapter = "Preámbulo", "Sin capítulo"
    label, buffer = "Preámbulo", []
    heading_lines = 0  # líneas de título/capítulo/sección pendientes de completar

    # En los PDF consolidados del BOE el cuerpo empieza tras "TEXTO CONSOLIDADO";
    # todo lo anterior es portada e índice.
    marker = text.find("TEXTO CONSOLIDADO")
    if marker != -1:
        head, text = text[:marker], text[marker:]
        first_line = head.strip().splitlines()[0:4]
        buffer = [" ".join(l.strip() for l in first_line)]  # título oficial de la norma

    def flush():
        content = "\n".join(buffer).strip()
        if label is None or len(content) < 40:
            return
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": source["boe"],
                    "norma_id": source["id"],
                    "norma": source["cita"],
                    "ambito": source["ambito"],
                    "vigencia_desde": source.get("vigencia_desde", ""),
                    "vigencia_hasta": source.get("vigencia_hasta", ""),
                    "titulo": current_title[:200],
                    "capitulo": current_chapter[:200],
                    "articulo": label,
                },
            )
        )

    for raw in text.splitlines():
        line = raw.strip()
        if not line or NOISE_RE.match(line) or TOC_RE.search(line) or line.isdigit():
            continue

        if TITLE_RE.match(line):
            flush()
            buffer, label, heading_lines = [], None, 1
            current_title, current_chapter = line, "Sin capítulo"
            continue
        if CHAPTER_RE.match(line) or SECTION_RE.match(line):
            flush()
            if CHAPTER_RE.match(line):
                current_chapter = line
            else:
                current_chapter = f"{current_chapter.split(' | ')[0]} | {line}"
            buffer, label, heading_lines = [], None, 1
            continue

        new_label = section_label(line)
        if new_label:
            flush()
            label, buffer, heading_lines = new_label, [line], 0
        elif label is None and heading_lines < 4:
            # Continuación del nombre del título/capítulo (ocupa varias líneas en el PDF)
            if current_chapter == "Sin capítulo":
                current_title += " " + line
            else:
                current_chapter += " " + line
            heading_lines += 1
        else:
            if label is None:
                label = "Texto sin artículo"
            buffer.append(line)
    flush()

    # Entradas del índice que ocupan varias líneas: quedan como secciones casi vacías
    # con la misma etiqueta que la sección real. Se descartan.
    labels = [d.metadata["articulo"] for d in documents]
    documents = [
        d for d in documents
        if not (len(d.page_content.split("\n", 1)[-1]) < 120 and labels.count(d.metadata["articulo"]) > 1)
    ]

    # Si un artículo aparece dos veces (p. ej. ley + reglamento en el mismo PDF),
    # se distinguen añadiendo un sufijo en el orden de aparición.
    counts: Dict[str, int] = {}
    for d in documents:
        lab = d.metadata["articulo"]
        counts[lab] = counts.get(lab, 0) + 1
        d.metadata["seccion_n"] = counts[lab]
    return documents


def filtrar_rango(docs: List[Document], desde: int, hasta: int) -> List[Document]:
    """Conserva solo los artículos cuyo número está en [desde, hasta]."""
    out = []
    for d in docs:
        m = re.match(r"Artículo (\d+)", d.metadata["articulo"])
        if m and desde <= int(m.group(1)) <= hasta:
            out.append(d)
    return out


def load_pdf(source: Dict) -> List[Document]:
    logger.info(f"[{source['id']}] Abriendo {source['file']}")
    with pymupdf.open(source["file"]) as doc:
        text = "\n".join(page.get_text() for page in doc)
    docs = parse_text(text, source)
    if source.get("articulos_rango"):
        docs = filtrar_rango(docs, *source["articulos_rango"])
    logger.info(f"[{source['id']}] {len(docs)} artículos/disposiciones detectados")
    return docs


def chunk(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    for c in chunks:
        header = f"{c.metadata['norma']} - {c.metadata['articulo']}"
        # Prefijo requerido por los modelos e5 + encabezado para que cada trozo sea autocontenido
        c.page_content = f"passage: {header}. {c.page_content}"
    return chunks


def chunk_ids(chunks: List[Document]) -> List[str]:
    ids, per_section = [], {}
    for c in chunks:
        key = f"{c.metadata['norma_id']}::{c.metadata['articulo']}::{c.metadata['seccion_n']}"
        per_section[key] = per_section.get(key, 0) + 1
        ids.append(f"{key}::{per_section[key]}")
    return ids


def ingest(reset: bool = False, only: Optional[List[str]] = None):
    import vectorstore

    sources = [s for s in load_sources() if not only or s["id"] in only]
    logger.info(f"Base vectorial: {vectorstore.backend()} · embeddings: {vectorstore.describe_embeddings()}")
    db = vectorstore.open_store(vectorstore.make_embeddings(), CHROMA_PATH)

    if reset:
        logger.info("Borrando la colección existente...")
        db.reset_collection()

    for source in sources:
        if not os.path.exists(source["file"]):
            logger.warning(
                f"[{source['id']}] No existe {source['file']}. Descárgalo con: python download_boe.py"
            )
            continue
        chunks = chunk(load_pdf(source))
        # Sustituir lo indexado antes de esta norma evita duplicados al re-ejecutar
        db.delete(where={"norma_id": source["id"]})
        db.add_documents(chunks, ids=chunk_ids(chunks))
        logger.info(f"[{source['id']}] {len(chunks)} fragmentos indexados")

    logger.info("Ingesta completada.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Borra toda la colección antes de indexar")
    parser.add_argument("--only", nargs="*", help="IDs de sources.json a indexar")
    args = parser.parse_args()
    ingest(reset=args.reset, only=args.only)
