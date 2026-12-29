"""Comprueba, uno a uno, los servicios configurados en .env antes de la ingesta o del despliegue.

    python comprobar_servicios.py
"""

import sys

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import json

import llm
import vectorstore


def base_de_datos() -> str:
    if vectorstore.backend() != "supabase":
        return "Chroma local (VECTOR_BACKEND no es supabase)"
    db = vectorstore.open_store(None, "")
    normas = db.normas_indexadas()
    return f"conectada; normas indexadas: {', '.join(sorted(normas)) or 'ninguna todavía (falta python ingest.py --reset)'}"


def embeddings() -> str:
    v = vectorstore.make_embeddings().embed_query("query: renovación del TIE")
    return f"{vectorstore.describe_embeddings()}, {len(v)} dimensiones"


def modelo() -> str:
    texto = llm.get_llm().invoke("Responde solo con la palabra: correcto").content
    if not (texto or "").strip():
        raise RuntimeError("el modelo devolvió una respuesta vacía")
    return f"{llm.describe()} responde: {texto.strip()[:60]}"


def modelo_json() -> str:
    from langchain_core.output_parsers import JsonOutputParser

    r = llm.get_llm(json_mode=True).invoke('Devuelve únicamente este JSON: {"ok": "yes"}').content
    datos = JsonOutputParser().parse(r)
    if not isinstance(datos, dict) or datos.get("ok") != "yes":
        raise RuntimeError(f"JSON inesperado: {json.dumps(datos)[:100]} (prueba LLM_JSON_MODE=off en .env)")
    return "correcto"


def main() -> int:
    fallos = 0
    for nombre, prueba in (("Base de datos", base_de_datos), ("Embeddings", embeddings),
                           ("Modelo de IA", modelo), ("Modelo de IA (JSON)", modelo_json)):
        try:
            print(f"[OK]    {nombre}: {prueba()}")
        except KeyError as e:
            fallos += 1
            print(f"[FALLO] {nombre}: falta {e} en .env")
        except Exception as e:
            fallos += 1
            print(f"[FALLO] {nombre}: {type(e).__name__}: {str(e)[:300]}")
    print("\nTodo listo." if not fallos else f"\n{fallos} prueba(s) con fallo.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
