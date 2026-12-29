"""Proveedor del modelo de lenguaje, configurable por variables de entorno.

LLM_PROVIDER=ollama (por defecto): modelo local con Ollama, sin coste.
LLM_PROVIDER=openai: cualquier API compatible con OpenAI (p. ej. proveedores con servidores en
la UE como Mistral, Scaleway u OVHcloud). Se configura con:
    LLM_API_BASE   URL base de la API (p. ej. https://api.mistral.ai/v1)
    LLM_API_KEY    clave de la API (nunca en el código ni en Git: usar un .env)
                   (Cloudflare Workers AI: se deduce de CLOUDFLARE_ACCOUNT_ID)
    LLM_MODEL      nombre del modelo en ese proveedor
"""

import os
from functools import lru_cache
from urllib.parse import urlparse

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("LLM_MODEL") or os.getenv("OLLAMA_MODEL", "gpt-oss:20b")


def api_base() -> str:
    """URL de la API. Con Cloudflare Workers AI basta con CLOUDFLARE_ACCOUNT_ID."""
    base, cuenta = os.getenv("LLM_API_BASE"), os.getenv("CLOUDFLARE_ACCOUNT_ID")
    if not base and cuenta:
        base = f"https://api.cloudflare.com/client/v4/accounts/{cuenta}/ai/v1"
    if not base:
        raise RuntimeError("Falta LLM_API_BASE (o CLOUDFLARE_ACCOUNT_ID) en la configuración")
    return base


def describe() -> str:
    if PROVIDER == "openai":
        return f"{MODEL} (API: {urlparse(api_base()).netloc})"
    return f"{MODEL} (Ollama local)"


@lru_cache(maxsize=2)
def get_llm(json_mode: bool = False):
    if PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        json_nativo = json_mode and os.getenv("LLM_JSON_MODE", "on").lower() != "off"
        kwargs = {"model_kwargs": {"response_format": {"type": "json_object"}}} if json_nativo else {}
        return ChatOpenAI(
            model=MODEL,
            base_url=api_base(),
            api_key=os.environ["LLM_API_KEY"],
            temperature=0,
            timeout=120,
            # Explícito porque algunos proveedores cortan la respuesta muy pronto (Cloudflare: 256 tokens)
            extra_body={"max_tokens": int(os.getenv("LLM_MAX_TOKENS", "6000"))},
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
