"""Base vectorial y embeddings, configurables por variables de entorno.

VECTOR_BACKEND=chroma (por defecto): base local en ./chroma_db, como hasta ahora.
VECTOR_BACKEND=supabase: Postgres con pgvector (Supabase u otro). Se configura con:
    DATABASE_URL   cadena de conexión de Postgres (en Supabase: "Session pooler")

EMBEDDINGS_PROVIDER=local (por defecto): intfloat/multilingual-e5-large en el ordenador (PyTorch).
EMBEDDINGS_PROVIDER=cloudflare: Cloudflare Workers AI (bge-m3, multilingüe), sin PyTorch. Se configura con:
    CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN
EMBEDDINGS_PROVIDER=mistral: API de Mistral (mistral-embed), sin PyTorch. De pago. Se configura con:
    MISTRAL_API_KEY

La ingesta y la app deben usar el MISMO proveedor de embeddings: si se cambia, hay que
repetir la ingesta (python ingest.py --reset).
"""

import json
import os
import ssl
import threading
import time
from typing import Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

LOCAL_MODEL = "intfloat/multilingual-e5-large"
TABLA = os.getenv("VECTOR_TABLE", "documentos")


def backend() -> str:
    return os.getenv("VECTOR_BACKEND", "chroma").lower()


def embeddings_provider() -> str:
    return os.getenv("EMBEDDINGS_PROVIDER", "local").lower()


def describe_embeddings() -> str:
    if embeddings_provider() == "cloudflare":
        return "bge-m3 (Cloudflare Workers AI)"
    if embeddings_provider() == "mistral":
        return "mistral-embed (API de Mistral)"
    return "Multilingual E5 Large (local)"


# --------------------------------------------------------------------------- embeddings
class ApiEmbeddings(Embeddings):
    """Cliente mínimo de una API de embeddings compatible con OpenAI. Reintenta si hay límite de uso."""

    def __init__(self, url: str, api_key: str, model: str, lote: int = 16, pausa: float = 0.0):
        self.url, self.api_key, self.model, self.lote, self.pausa = url, api_key, model, lote, pausa

    def _post(self, textos: List[str]) -> List[List[float]]:
        import httpx

        for intento in range(5):
            r = httpx.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": textos},
                timeout=60,
            )
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** intento)
                continue
            break
        if r.status_code >= 400:  # el mensaje del proveedor explica el motivo (clave, saldo, límite diario...)
            raise RuntimeError(f"La API de embeddings respondió {r.status_code}: {r.text[:300]}")
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectores: List[List[float]] = []
        for i in range(0, len(texts), self.lote):
            if i and self.pausa:
                time.sleep(self.pausa)
            vectores += self._post(texts[i:i + self.lote])
        return vectores

    def embed_query(self, text: str) -> List[float]:
        return self._post([text])[0]


def make_embeddings() -> Embeddings:
    if embeddings_provider() == "cloudflare":
        cuenta = os.environ["CLOUDFLARE_ACCOUNT_ID"]
        return ApiEmbeddings(
            f"https://api.cloudflare.com/client/v4/accounts/{cuenta}/ai/v1/embeddings",
            os.environ["CLOUDFLARE_API_TOKEN"], "@cf/baai/bge-m3",
        )
    if embeddings_provider() == "mistral":
        return ApiEmbeddings("https://api.mistral.ai/v1/embeddings", os.environ["MISTRAL_API_KEY"],
                             "mistral-embed", pausa=1.1)
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=LOCAL_MODEL, model_kwargs={"device": "cpu"})


# --------------------------------------------------------------------------- Postgres / pgvector
def _where_sql(where: Optional[dict], params: list) -> str:
    """Traduce el filtro estilo Chroma ({"a": 1}, {"a": {"$in": [...]}}, {"$and": [...]}) a SQL."""
    if not where:
        return "TRUE"
    partes = []
    for clave, valor in where.items():
        if clave in ("$and", "$or"):
            union = " AND " if clave == "$and" else " OR "
            partes.append("(" + union.join(_where_sql(w, params) for w in valor) + ")")
        elif isinstance(valor, dict):
            for op, v in valor.items():
                if op == "$in":
                    params += [clave, [str(x) for x in v]]
                    partes.append("metadata->>%s::text = ANY(%s::text[])")
                elif op == "$eq":
                    params += [clave, str(v)]
                    partes.append("metadata->>%s::text = %s::text")
                elif op == "$ne":
                    params += [clave, str(v)]
                    partes.append("metadata->>%s::text IS DISTINCT FROM %s::text")
                else:
                    raise ValueError(f"Operador no soportado: {op}")
        else:
            params += [clave, str(valor)]
            partes.append("metadata->>%s::text = %s::text")
    return " AND ".join(partes)


def _vector(v: List[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def conectar(dsn: str):
    """Abre la conexión con pg8000, escrito solo en Python: Windows (Control de aplicaciones) bloquea
    las DLL de psycopg. Con sslmode=require cifra sin verificar el certificado, igual que libpq."""
    import pg8000.dbapi

    u = urlparse(dsn)
    if not (u.scheme.startswith("postgres") and u.hostname and u.username):
        raise ValueError("DATABASE_URL no es válida: debe empezar por postgresql:// y llevar usuario, contraseña y servidor")
    contexto = None
    if parse_qs(u.query).get("sslmode", ["require"])[0] != "disable":
        contexto = ssl.create_default_context()
        contexto.check_hostname = False
        contexto.verify_mode = ssl.CERT_NONE
    conn = pg8000.dbapi.connect(
        user=unquote(u.username), password=unquote(u.password or ""), host=u.hostname, port=u.port or 5432,
        database=unquote(u.path.lstrip("/")) or "postgres", ssl_context=contexto, timeout=60, tcp_keepalive=True,
    )
    conn.autocommit = True
    return conn


class PgVectorStore:
    """Misma interfaz que usa la app de Chroma: get, similarity_search, add_documents, delete."""

    def __init__(self, dsn: str, embedding_function: Embeddings, tabla: str = TABLA):
        self.dsn = dsn
        self.emb = embedding_function
        self.tabla = tabla
        self._conn = None
        self._lock = threading.Lock()  # la app comparte esta conexión entre las sesiones de todos los usuarios

    def _ejecutar(self, sql: str, params=None, fetch=True):
        from pg8000.exceptions import InterfaceError

        with self._lock:
            for intento in range(2):  # reconecta una vez si Supabase cerró la conexión inactiva
                try:
                    if self._conn is None:
                        self._conn = conectar(self.dsn)
                    cur = self._conn.cursor()
                    cur.execute(sql, params or ())
                    return cur.fetchall() if fetch else None
                except (InterfaceError, OSError):
                    self._conn = None
                    if intento:
                        raise

    def crear_tabla(self, dimension: int):
        self._ejecutar("CREATE EXTENSION IF NOT EXISTS vector", fetch=False)
        self._ejecutar(
            f"CREATE TABLE IF NOT EXISTS {self.tabla} (id text PRIMARY KEY, contenido text NOT NULL, "
            f"metadata jsonb NOT NULL, embedding vector({dimension}) NOT NULL)",
            fetch=False,
        )
        self._ejecutar(
            f"CREATE INDEX IF NOT EXISTS {self.tabla}_meta_idx ON {self.tabla} USING gin (metadata)", fetch=False
        )
        self._ejecutar(
            f"CREATE INDEX IF NOT EXISTS {self.tabla}_emb_idx ON {self.tabla} "
            "USING hnsw (embedding vector_cosine_ops)",
            fetch=False,
        )
        # Supabase expone las tablas de "public" por su API REST: se activa RLS sin políticas
        # para que nadie pueda leer ni escribir por esa vía (la app se conecta directamente).
        self._ejecutar(f"ALTER TABLE {self.tabla} ENABLE ROW LEVEL SECURITY", fetch=False)

    def reset_collection(self):
        self._ejecutar(f"DROP TABLE IF EXISTS {self.tabla}", fetch=False)

    def add_documents(self, docs: List[Document], ids: List[str]):
        if not docs:
            return
        vectores = self.emb.embed_documents([d.page_content for d in docs])
        self.crear_tabla(len(vectores[0]))
        filas = [(i, d.page_content, json.dumps(d.metadata, ensure_ascii=False), _vector(v))
                 for i, d, v in zip(ids, docs, vectores)]
        for n in range(0, len(filas), 50):  # por lotes: una petición por fila sería muy lento por internet
            lote = filas[n:n + 50]
            self._ejecutar(
                f"INSERT INTO {self.tabla} (id, contenido, metadata, embedding) VALUES "
                + ", ".join(["(%s::text, %s::text, %s::jsonb, %s::vector)"] * len(lote))
                + " ON CONFLICT (id) DO UPDATE SET contenido = EXCLUDED.contenido, "
                "metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding",
                [valor for fila in lote for valor in fila],
                fetch=False,
            )

    def _existe(self) -> bool:
        return bool(self._ejecutar("SELECT to_regclass(%s::text)", [self.tabla])[0][0])

    def delete(self, where: Optional[dict] = None):
        if not self._existe():
            return
        params: list = []
        self._ejecutar(f"DELETE FROM {self.tabla} WHERE {_where_sql(where, params)}", params, fetch=False)

    def get(self, where: Optional[dict] = None) -> Dict[str, list]:
        params: list = []
        filas = self._ejecutar(
            f"SELECT id, contenido, metadata FROM {self.tabla} WHERE {_where_sql(where, params)}", params
        ) if self._existe() else []
        return {"ids": [f[0] for f in filas], "documents": [f[1] for f in filas], "metadatas": [f[2] for f in filas]}

    def similarity_search(self, query: str, k: int = 4, filter: Optional[dict] = None) -> List[Document]:
        if not self._existe():
            return []
        params: list = []
        cond = _where_sql(filter, params)
        params += [_vector(self.emb.embed_query(query)), k]
        filas = self._ejecutar(
            f"SELECT contenido, metadata FROM {self.tabla} WHERE {cond} "
            "ORDER BY embedding <=> %s::vector LIMIT %s::int",
            params,
        )
        return [Document(page_content=c, metadata=m) for c, m in filas]

    def normas_indexadas(self) -> List[str]:
        if not self._existe():
            return []
        return [f[0] for f in self._ejecutar(f"SELECT DISTINCT metadata->>'norma_id' FROM {self.tabla}")]


def open_store(embedding_function: Embeddings, chroma_path: str):
    if backend() == "supabase":
        return PgVectorStore(os.environ["DATABASE_URL"], embedding_function)
    from langchain_chroma import Chroma

    return Chroma(persist_directory=chroma_path, embedding_function=embedding_function)
