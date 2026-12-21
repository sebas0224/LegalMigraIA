"""Vigilancia diaria del BOE con su API oficial de datos abiertos (no hace scraping de la web).

Hace dos comprobaciones:
1. Normas ya indexadas (sources.json): consulta sus metadatos; si el BOE ha publicado una nueva
   versión consolidada (cambia 'fecha_actualizacion') o la norma aparece derogada, descarga el PDF
   nuevo y vuelve a indexar SOLO esa norma.
2. Sumario del BOE del día: busca disposiciones nuevas con palabras clave del ámbito (extranjería,
   nacionalidad, homologación...). Esas NO se añaden solas: se listan en el informe para que una
   persona decida si se incorporan a sources.json (una norma nueva puede requerir otros cambios).

Uso:
    python boe_monitor.py                 # comprobación del día
    python boe_monitor.py --dias 7        # revisa los sumarios de los últimos 7 días
    python boe_monitor.py --sin-reingesta # solo avisa, no descarga ni indexa

Programarlo cada día: ver README (Programador de tareas de Windows o cron en Docker).
Resultados: boe_estado.json (estado) y novedades_boe.md (informe acumulado, lo más reciente arriba).
Si SMTP_* y MONITOR_EMAIL están configurados, envía el resumen por correo cuando hay novedades.
"""

try:  # carga .env si existe (antes de importar módulos que leen la configuración)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from typing import Dict, Iterator, List, Optional

API = "https://www.boe.es/datosabiertos/api"
ESTADO_PATH = os.getenv("BOE_ESTADO_PATH", "boe_estado.json")
INFORME_PATH = os.getenv("BOE_INFORME_PATH", "novedades_boe.md")

PALABRAS_CLAVE = [
    "extranjer", "extranjería", "inmigración", "protección internacional", "asilo", "apátrida",
    "visado", "nacionalidad", "homologación", "títulos universitarios extranjeros", "título extranjero",
    "reconocimiento de títulos", "reconocimiento académico", "ley orgánica 4/2000", "1155/2024",
    "1074/2026", "889/2022", "1004/2015", "1625/2016", "residencia y trabajo", "arraigo",
]


def http_json(url: str) -> Optional[dict]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "LegalMigraIA-monitor/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:  # p. ej. día sin BOE (domingos)
            return None
        raise


def buscar_clave(obj, clave: str):
    """Primer valor de 'clave' en una estructura JSON anidada (el BOE mezcla listas y objetos)."""
    if isinstance(obj, dict):
        if clave in obj:
            return obj[clave]
        for v in obj.values():
            r = buscar_clave(v, clave)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = buscar_clave(v, clave)
            if r is not None:
                return r
    return None


def _texto(v) -> str:
    if isinstance(v, dict):
        return str(v.get("texto") or v.get("codigo") or "")
    return str(v or "")


def items_sumario(obj, seccion: str = "", departamento: str = "") -> Iterator[Dict]:
    """Recorre el sumario y devuelve cada disposición con su sección y departamento."""
    if isinstance(obj, list):
        for v in obj:
            yield from items_sumario(v, seccion, departamento)
    elif isinstance(obj, dict):
        if "identificador" in obj and "titulo" in obj:
            yield {
                "id": obj["identificador"],
                "titulo": obj["titulo"],
                "url": obj.get("url_html") or _texto(obj.get("url_pdf")),
                "seccion": seccion,
                "departamento": departamento,
            }
            return
        if "codigo" in obj and "departamento" in obj and "nombre" in obj:
            seccion = obj["nombre"]
        if "codigo" in obj and ("item" in obj or "epigrafe" in obj) and "nombre" in obj:
            departamento = obj["nombre"]
        for v in obj.values():
            yield from items_sumario(v, seccion, departamento)


def relevante(titulo: str) -> List[str]:
    t = titulo.lower()
    return [k for k in PALABRAS_CLAVE if k in t]


def cargar_estado() -> dict:
    try:
        with open(ESTADO_PATH, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"normas": {}, "sumarios_revisados": []}


def guardar_estado(estado: dict) -> None:
    with open(ESTADO_PATH, "w", encoding="utf-8") as f:
        json.dump(estado, f, ensure_ascii=False, indent=2)


def comprobar_normas(sources: List[dict], estado: dict) -> List[dict]:
    """Devuelve las normas que han cambiado desde la última comprobación."""
    cambios = []
    for s in sources:
        datos = http_json(f"{API}/legislacion-consolidada/id/{s['boe']}/metadatos")
        if not datos:
            continue
        actualizada = buscar_clave(datos, "fecha_actualizacion")
        derogada = _texto(buscar_clave(datos, "estatus_derogacion")).upper() == "S"
        previo = estado["normas"].get(s["id"], {})
        if previo and (actualizada != previo.get("fecha_actualizacion") or derogada != previo.get("derogada", False)):
            cambios.append({**s, "fecha_actualizacion": actualizada, "derogada": derogada,
                            "antes": previo.get("fecha_actualizacion")})
        estado["normas"][s["id"]] = {"fecha_actualizacion": actualizada, "derogada": derogada,
                                     "comprobado": datetime.now().isoformat(timespec="seconds")}
    return cambios


def revisar_sumarios(dias: int, estado: dict) -> List[dict]:
    novedades = []
    for n in range(dias):
        dia = date.today() - timedelta(days=n)
        clave = dia.strftime("%Y%m%d")
        if clave in estado["sumarios_revisados"]:
            continue
        datos = http_json(f"{API}/boe/sumario/{clave}")
        if datos:
            for it in items_sumario(buscar_clave(datos, "sumario") or datos):
                claves = relevante(it["titulo"])
                if claves:
                    novedades.append({**it, "fecha": dia.isoformat(), "palabras": claves})
        estado["sumarios_revisados"] = (estado["sumarios_revisados"] + [clave])[-60:]
    return novedades


def reindexar(norma_id: str, fichero: str) -> str:
    if os.path.exists(fichero):
        os.remove(fichero)  # fuerza la descarga de la versión consolidada nueva
    for cmd in (["download_boe.py"], ["ingest.py", "--only", norma_id]):
        r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
        if r.returncode != 0:
            return f"❌ Error en {' '.join(cmd)}: {r.stderr.strip()[-300:]}"
    return "✅ Descargada e indexada de nuevo"


def informe(cambios: List[dict], novedades: List[dict], resultados: Dict[str, str]) -> str:
    hoy = datetime.now().strftime("%d/%m/%Y %H:%M")
    lineas = [f"## Revisión del BOE · {hoy}\n"]
    if not cambios and not novedades:
        lineas.append("Sin cambios en las normas indexadas ni disposiciones nuevas relevantes.\n")
    if cambios:
        lineas.append("### Normas indexadas que han cambiado")
        for c in cambios:
            txt = "⚠️ **DEROGADA** — revisar sources.json y la lógica de fechas" if c["derogada"] else "nueva versión consolidada"
            lineas.append(f"- **{c['cita']}** ({c['boe']}): {txt} (antes {c['antes']}, ahora {c['fecha_actualizacion']}). "
                          f"{resultados.get(c['id'], '')}")
        lineas.append("")
    if novedades:
        lineas.append("### Disposiciones nuevas que pueden afectar (revisar a mano)")
        for n in novedades:
            lineas.append(f"- {n['fecha']} · [{n['id']}]({n['url']}) — {n['titulo']} "
                          f"_(coincide: {', '.join(n['palabras'][:3])})_")
        lineas.append("")
    return "\n".join(lineas)


def main(dias: int = 1, reingesta: bool = True) -> str:
    with open("sources.json", encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    estado = cargar_estado()
    primera_vez = not estado["normas"]

    cambios = comprobar_normas(sources, estado)
    novedades = revisar_sumarios(dias, estado)
    resultados = {}
    if reingesta:
        for c in cambios:
            if not c["derogada"]:
                resultados[c["id"]] = reindexar(c["id"], c["file"])
    guardar_estado(estado)

    texto = informe(cambios, novedades, resultados)
    if primera_vez:
        texto += "\n_Primera ejecución: se ha guardado la fecha de cada norma como referencia._\n"
    previo = open(INFORME_PATH, encoding="utf-8").read() if os.path.exists(INFORME_PATH) else ""
    with open(INFORME_PATH, "w", encoding="utf-8") as f:
        f.write(texto + "\n" + previo)

    destino = os.getenv("MONITOR_EMAIL")
    if (cambios or novedades) and destino:
        try:
            import mailer

            mailer.enviar([destino], "LegalMigra IA · novedades en el BOE", texto)
        except Exception as e:  # el aviso por correo es opcional
            print(f"No se pudo enviar el correo de aviso: {e}")
    print(texto)
    return texto


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dias", type=int, default=1, help="Días de sumario a revisar hacia atrás")
    p.add_argument("--sin-reingesta", action="store_true", help="Solo avisar, sin descargar ni indexar")
    a = p.parse_args()
    main(a.dias, not a.sin_reingesta)
