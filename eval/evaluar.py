"""Evalúa el agente con la batería eval/eval_set.json usando el modelo y la base vectorial reales.

Uso (desde la carpeta del proyecto, con Ollama arrancado y la ingesta hecha):
    python eval/evaluar.py                 # todas las preguntas
    python eval/evaluar.py --solo ext-01 hom-02
    python eval/evaluar.py --verificar     # además pasa la verificación de alucinaciones (más lento)

Mide, por pregunta:
- recuperación: ¿el RAG trajo los artículos esperados?
- cita: ¿la respuesta cita esos artículos?
- contenido: ¿la respuesta menciona los datos clave (plazos, niveles...)?
Guarda el detalle en eval_resultados/AAAAMMDD_HHMM.md y .json para comparar entre versiones
(p. ej. modelo local frente a un modelo por API).
"""

try:  # carga .env si existe (antes de importar módulos que leen la configuración)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


import argparse
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_es import ONBOARDING_QUESTIONS, build_graph  # noqa: E402
import llm  # noqa: E402

SET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_set.json")


def normalizar(t: str) -> str:
    t = unicodedata.normalize("NFD", (t or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def menciona(respuesta: str, frase: str) -> bool:
    """La frase puede tener variantes separadas por '|' (basta con una)."""
    return any(normalizar(v.strip()) in normalizar(respuesta) for v in frase.split("|"))


def numero_articulo(articulo: str) -> str:
    m = re.search(r"Artículo (\d+)", articulo)
    return m.group(1) if m else ""


def cita_articulo(respuesta: str, articulo: str) -> bool:
    n = numero_articulo(articulo)
    if n:
        return bool(re.search(rf"(art[íi]culo|art\.?)\s*{n}\b", respuesta, re.IGNORECASE))
    return normalizar(articulo) in normalizar(respuesta)


def perfil_completo(item: dict) -> dict:
    """Rellena las preguntas de perfil no indicadas para que el flujo vaya directo a la respuesta."""
    ambito = item["ambito"]
    perfil = {k: "(no indicado)" for k in ONBOARDING_QUESTIONS[ambito]}
    perfil.update(item.get("perfil", {}))
    perfil.update({"ambito": ambito, "chosen_path": item["via"]})
    return perfil


def ejecutar(app, item: dict, fast: bool) -> dict:
    if item.get("fecha"):
        os.environ["LEGALMIGRA_FECHA"] = item["fecha"]
    else:
        os.environ.pop("LEGALMIGRA_FECHA", None)
    estado, t0 = {}, time.time()
    entrada = {"question": item.get("pregunta", ""), "user_profile": perfil_completo(item), "fast_mode": fast}
    for paso in app.stream(entrada, stream_mode="updates"):
        for _, salida in paso.items():
            estado.update(salida or {})
    respuesta = estado.get("generation", "")
    recuperados = {(d.metadata.get("norma_id"), d.metadata.get("articulo")) for d in estado.get("documents") or []}
    esperados = [tuple(a) for a in item["articulos"]]
    claves = item.get("debe_mencionar", [])
    return {
        "id": item["id"],
        "segundos": round(time.time() - t0, 1),
        "recuperacion": sum(a in recuperados for a in esperados) / max(len(esperados), 1),
        "cita": sum(cita_articulo(respuesta, a[1]) for a in esperados) / max(len(esperados), 1),
        "contenido": sum(menciona(respuesta, c) for c in claves) / max(len(claves), 1),
        "faltan_articulos": [f"{n} {a}" for n, a in esperados if (n, a) not in recuperados],
        "faltan_datos": [c for c in claves if not menciona(respuesta, c)],
        "respuesta": respuesta,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--solo", nargs="*", help="IDs de preguntas a evaluar")
    p.add_argument("--verificar", action="store_true", help="Desactiva el modo rápido (verifica alucinaciones)")
    a = p.parse_args()

    items = json.load(open(SET_PATH, encoding="utf-8"))["items"]
    if a.solo:
        items = [i for i in items if i["id"] in a.solo]
    app = build_graph()
    resultados = []
    for item in items:
        print(f"→ {item['id']}...", flush=True)
        try:
            resultados.append(ejecutar(app, item, fast=not a.verificar))
        except Exception as e:
            resultados.append({"id": item["id"], "error": str(e), "recuperacion": 0, "cita": 0, "contenido": 0})

    def media(k):
        return sum(r[k] for r in resultados) / max(len(resultados), 1)

    sello = datetime.now().strftime("%Y%m%d_%H%M")
    os.makedirs("eval_resultados", exist_ok=True)
    lineas = [
        f"# Evaluación LegalMigra IA · {sello}",
        f"Modelo: {llm.describe()} · Preguntas: {len(resultados)}",
        "",
        f"**Recuperación:** {media('recuperacion'):.0%} · **Cita correcta:** {media('cita'):.0%} · "
        f"**Datos clave:** {media('contenido'):.0%}",
        "",
        "| ID | Recuperación | Cita | Datos clave | Segundos | Qué falla |",
        "|---|---|---|---|---|---|",
    ]
    for r in resultados:
        falla = r.get("error") or "; ".join(r.get("faltan_articulos", []) + r.get("faltan_datos", [])) or "—"
        lineas.append(f"| {r['id']} | {r['recuperacion']:.0%} | {r['cita']:.0%} | {r['contenido']:.0%} | "
                      f"{r.get('segundos', '-')} | {falla} |")
    informe = "\n".join(lineas)
    with open(f"eval_resultados/{sello}.md", "w", encoding="utf-8") as f:
        f.write(informe + "\n")
    with open(f"eval_resultados/{sello}.json", "w", encoding="utf-8") as f:
        json.dump({"modelo": llm.describe(), "resultados": resultados}, f, ensure_ascii=False, indent=2)
    print("\n" + informe)


if __name__ == "__main__":
    main()
