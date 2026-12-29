import os

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import vectorstore


def test_filtro_chroma_a_sql():
    params = []
    sql = vectorstore._where_sql(
        {"$and": [{"ambito": "extranjeria"}, {"norma_id": {"$in": ["A", "B"]}}, {"articulo": "Artículo 9"}]}, params
    )
    assert sql == ("(metadata->>%s::text = %s::text AND metadata->>%s::text = ANY(%s::text[]) "
                   "AND metadata->>%s::text = %s::text)")
    assert params == ["ambito", "extranjeria", "norma_id", ["A", "B"], "articulo", "Artículo 9"]
    assert vectorstore._where_sql(None, []) == "TRUE"


def test_por_defecto_chroma_y_embeddings_locales(monkeypatch):
    monkeypatch.delenv("VECTOR_BACKEND", raising=False)
    monkeypatch.delenv("EMBEDDINGS_PROVIDER", raising=False)
    assert vectorstore.backend() == "chroma"
    assert "local" in vectorstore.describe_embeddings()


def test_api_embeddings_por_lotes(monkeypatch):
    llamadas = []
    emb = vectorstore.ApiEmbeddings("http://x", "x", "m", lote=2)
    monkeypatch.setattr(vectorstore.time, "sleep", lambda s: None)
    monkeypatch.setattr(emb, "_post", lambda textos: llamadas.append(textos) or [[0.1]] * len(textos))
    assert len(emb.embed_documents(["a", "b", "c"])) == 3
    assert llamadas == [["a", "b"], ["c"]]


def test_cloudflare_solo_necesita_cuenta_y_token(monkeypatch):
    import llm

    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "abc")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "cloudflare")
    monkeypatch.delenv("LLM_API_BASE", raising=False)
    base = "https://api.cloudflare.com/client/v4/accounts/abc/ai/v1"
    assert llm.api_base() == base
    assert vectorstore.make_embeddings().url == base + "/embeddings"


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="sin Postgres con pgvector (TEST_DATABASE_URL)")
def test_pgvector_misma_interfaz_que_chroma():
    db = vectorstore.PgVectorStore(os.environ["TEST_DATABASE_URL"], DeterministicFakeEmbedding(size=8), tabla="prueba_vs")
    db.reset_collection()
    assert db.get({"norma_id": "A"})["ids"] == []
    docs = [Document(page_content=f"texto {i}", metadata={"norma_id": n, "articulo": f"Artículo {i}"})
            for i, n in enumerate(["A", "A", "B"])]
    db.add_documents(docs, ids=["A::1", "A::2", "B::1"])
    db.add_documents(docs[:1], ids=["A::1"])  # repetir no duplica
    assert sorted(db.get({"norma_id": "A"})["ids"]) == ["A::1", "A::2"]
    res = db.similarity_search("texto 2", k=5, filter={"norma_id": {"$in": ["B"]}})
    assert [d.metadata["norma_id"] for d in res] == ["B"]
    assert sorted(db.normas_indexadas()) == ["A", "B"]
    db._conn._usock.close() if hasattr(db._conn, "_usock") else db._conn.close()  # corte: debe reconectar solo
    db.delete({"norma_id": "A"})
    assert db.get()["ids"] == ["B::1"]
    db.reset_collection()
