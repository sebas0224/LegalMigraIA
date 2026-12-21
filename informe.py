"""Informe descargable de la consulta: perfil, opciones evaluadas, vía elegida y respuesta.

Se compone solo con lo que ya se generó en la conversación (no hace otra llamada al LLM),
para que el informe no añada información nueva sin fuente.
"""

import html
from datetime import date
from typing import Dict, List, Optional

import markdown

from graph_es import AMBITOS, AVISO_LEGAL, ONBOARDING_QUESTIONS, load_cases, tabla_comparativa


def _pregunta(ambito: str, key: str) -> str:
    q = ONBOARDING_QUESTIONS.get(ambito, {}).get(key, key.replace("hom_", "").replace("_", " ").capitalize())
    return q.split("?")[0] + "?" if "?" in q else q


def build_report_md(
    profile: Dict,
    eligibility: Optional[Dict],
    answer: str,
    sources: List[str],
    fecha: date,
) -> str:
    ambito = profile.get("ambito", "extranjeria")
    tramite = AMBITOS.get(ambito, ambito)
    casos = {c["id"]: c["name"] for c in load_cases(ambito)}
    elegido = profile.get("chosen_path", "")

    out = [
        "# Informe de orientación — LegalMigra IA",
        f"**Fecha:** {fecha:%d/%m/%Y}  ",
        f"**Ámbito:** {tramite}  ",
        f"**Vía elegida:** {casos.get(elegido, elegido) or '—'}",
        "",
        "## 1. Datos aportados por la persona usuaria",
        "",
        "| Pregunta | Respuesta |",
        "|---|---|",
    ]
    for key in ONBOARDING_QUESTIONS.get(ambito, {}):
        if profile.get(key):
            out.append(f"| {_pregunta(ambito, key)} | {str(profile[key]).replace('|', '/')} |")
    out.append("")

    out.append("## 2. Caminos posibles")
    results = (eligibility or {}).get("results") or []
    rec = (eligibility or {}).get("recommended") or {}
    if not results:
        out.append("\n_No hay diagnóstico de opciones en esta conversación._\n")
    else:
        out.append("\n### Cuadro comparativo\n")
        out.append(tabla_comparativa(results, rec.get("case_id")))
        out.append("\n### Detalle de cada camino")
    for n, r in enumerate(results, 1):
        estado = {"yes": "✅ Cumple", "no": "❌ No cumple"}.get(r.get("eligible"), "❓ Falta información")
        out.append(f"\n#### {n}. {r.get('case_name') or casos.get(r['case_id'], r['case_id'])} — {estado}")
        for label, key in (("Por qué", "why"), ("Ventajas", "pros"), ("Inconvenientes", "cons"), ("Falta confirmar", "missing")):
            if r.get(key):
                out.append(f"- **{label}:** " + "; ".join(r[key]))
    if rec.get("case_id"):
        out.append(f"\n**⭐ Mejor opción:** {rec.get('case_name') or casos.get(rec['case_id'], rec['case_id'])}")
        if rec.get("reason"):
            out.append(f"\n{rec['reason']}")
        if rec.get("vs_others"):
            out.append(f"\n**Frente a las demás:** {rec['vs_others']}")
    out.append("")

    out.append(f"## 3. Detalle de la vía elegida: {casos.get(elegido, elegido) or '—'}")
    out.append("")
    out.append(answer.replace(AVISO_LEGAL, "").strip() or "_Aún no se ha generado la respuesta._")
    out.append("")

    if sources:
        out.append("## 4. Fuentes consultadas")
        out.extend(f"- {s}" for s in sources)
        out.append("")

    out.append("---")
    out.append(AVISO_LEGAL.strip().lstrip("> "))
    return normalizar_tablas("\n".join(out))


def normalizar_tablas(md_text: str) -> str:
    """Python-Markdown solo reconoce una tabla si va precedida de una línea en blanco y sin
    sangría; el LLM a veces la pega al título ("**Requisitos**\n| ... |"). Streamlit sí la
    muestra bien, por eso el fallo solo se veía en el informe."""
    out, prev_table = [], False
    for line in md_text.splitlines():
        is_table = line.strip().startswith("|")
        if is_table:
            line = line.strip()
            if not prev_table and out and out[-1].strip():
                out.append("")
        elif prev_table and line.strip():
            out.append("")
        out.append(line)
        prev_table = is_table
    return "\n".join(out)


def to_html(md_text: str) -> str:
    body = markdown.markdown(normalizar_tablas(md_text), extensions=["tables"])
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>{html.escape('Informe LegalMigra IA')}</title>
<style>
 body{{font-family:Segoe UI,Arial,sans-serif;max-width:820px;margin:40px auto;padding:0 24px;line-height:1.5;color:#1f2937}}
 h1{{color:#1e3a8a;border-bottom:2px solid #1e3a8a;padding-bottom:6px}} h2{{color:#1e3a8a;margin-top:32px}}
 table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #d1d5db;padding:6px 10px;text-align:left;vertical-align:top}}
 th{{background:#eef2ff}} @media print{{body{{margin:0}}}}
</style></head><body>{body}</body></html>"""
