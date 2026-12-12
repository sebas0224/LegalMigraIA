"""Proveedor del modelo de lenguaje, configurable por variables de entorno.

LLM_PROVIDER=ollama (por defecto): modelo local con Ollama, sin coste.
LLM_PROVIDER=openai: cualquier API compatible con OpenAI (p. ej. proveedores con servidores en
la UE como Mistral, Scaleway u OVHcloud). Se configura con:
    LLM_API_BASE   URL base de la API (p. ej. https://api.mistral.ai/v1)
    LLM_API_KEY    clave de la API (nunca en el código ni en Git: usar un .env)
    LLM_MODEL      nombre del modelo en ese proveedor
"""

import os
from functools import lru_cache

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("LLM_MODEL") or os.getenv("OLLAMA_MODEL", "gpt-oss:20b")


def describe() -> str:
    if PROVIDER == "openai":
        return f"{MODEL} (API: {os.getenv('LLM_API_BASE', '?')})"
    return f"{MODEL} (Ollama local)"


@lru_cache(maxsize=2)
def get_llm(json_mode: bool = False):
    if PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {"model_kwargs": {"response_format": {"type": "json_object"}}} if json_mode else {}
        return ChatOpenAI(
            model=MODEL,
            base_url=os.environ["LLM_API_BASE"],
            api_key=os.environ["LLM_API_KEY"],
            temperature=0,
            timeout=120,
            **kwargs,
        )

    from langchain_ollama import ChatOllama

    kwargs = {"format": "json"} if json_mode else {}
    # Ollama usa por defecto una ventana de contexto pequeña: con varios artículos + perfil
    # el prompt se recorta y la respuesta sale cortada o mezclada.
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=MODEL,
        temperature=0,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")),
        **kwargs,
    )
