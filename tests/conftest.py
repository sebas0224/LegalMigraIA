"""Entorno de pruebas: embeddings falsos, LLM simulado y un índice Chroma con textos sintéticos
con el formato del BOE. No necesita PDFs, Ollama ni descargar modelos."""

import json
import os
import sys

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

TEXTOS = {
    "RD_1155_2024": """TEXTO CONSOLIDADO
CAPÍTULO II
Autorización de estancia de larga duración por estudios
Artículo 52. Definición.
Autorización de estancia por estudios superiores, movilidad de alumnos o voluntariado.
Artículo 55. Duración, prórroga y extinción.
La prórroga podrá solicitarse dentro de los tres meses posteriores a la fecha en que hubiera finalizado la vigencia.
Artículo 57. Acceso al empleo.
No podrá ser superior a las treinta horas semanales, según el artículo 52.
Artículo 80. Renovación de la autorización de residencia temporal y trabajo por cuenta ajena.
Deberá solicitarse durante los dos meses previos a la fecha de expiración de la vigencia de su autorización.
Artículo 81. Efectos de la renovación.
La renovación se hará por un periodo de cuatro años. Deberá solicitar en el plazo de un mes la tarjeta.
Artículo 209. Tarjeta de identidad de extranjero.
Deberán solicitarla personalmente en el plazo de un mes desde su entrada en España.""",
    "RD_889_2022": """TEXTO CONSOLIDADO
Artículo 9. Requisitos generales de los títulos extranjeros.
Los títulos extranjeros deberán ser oficiales y estar acreditados en su país de origen.
Artículo 18. Resolución.
La resolución se dictará y notificará en el plazo máximo de seis meses.
ANEXO
Profesiones reguladas: Enfermero, Médico, Fisioterapeuta, Maestro en Educación Primaria.""",
    "RD_1074_2026": """Índice
Artículo 11. Contenido preceptivo de la solicitud . . . . . . . 20
TEXTO CONSOLIDADO
Artículo 5. Requisitos específicos.
Hasta un máximo del 15 por ciento de reconocimiento por experiencia profesional.
Artículo 11. Contenido preceptivo de la solicitud.
Competencia lingüística en español equivalente o superior al nivel B2.
Artículo 13. Resolución del procedimiento y notificación.
La resolución se dictará y notificará en el plazo máximo de seis meses.
Artículo 14. Requisitos formativos complementarios.
El plazo máximo de superación será de cinco años desde la notificación.
Disposición transitoria única. Régimen transitorio de los procedimientos.
Podrán acogerse al nuevo régimen en un plazo máximo de treinta días naturales desde la entrada en vigor.
ANEXO
Profesiones reguladas: Enfermero/a, Médico/a, Fisioterapeuta.""",
    "RD_1004_2015": """TEXTO CONSOLIDADO
Artículo 6. Pruebas relativas al grado de integración.
Se exigirá el diploma DELE A2 y la prueba CCSE del Instituto Cervantes.
Artículo 11. Propuesta y resolución.
El plazo máximo para resolver será de un año; transcurrido sin resolución expresa se entenderá desestimada.
Artículo 12. Eficacia de la resolución.
Ciento ochenta días (180 días) desde la notificación para jurar o prometer.""",
    "ORDEN_JUS_1625_2016": """TEXTO CONSOLIDADO
Artículo 2. Iniciación del procedimiento.
Con el número de expediente se podrá consultar el estado de tramitación en la sede electrónica.
Artículo 11. Resolución.
Plazo de un año con silencio desestimatorio.""",
    "CODIGO_CIVIL": """TEXTO CONSOLIDADO
Artículo 16. Conflictos de leyes.
No es de nacionalidad.
Artículo 22. Residencia.
Diez años de residencia; dos años para nacionales de países iberoamericanos.
Artículo 30. Personalidad.
Fuera del rango.""",
}


@pytest.fixture(scope="session")
def indice(tmp_path_factory):
    os.environ["CHROMA_PATH"] = str(tmp_path_factory.mktemp("chroma"))
    import graph_es
    import ingest

    graph_es.CHROMA_PATH = os.environ["CHROMA_PATH"]
    graph_es.get_db.cache_clear()
    graph_es.make_embeddings = lambda: DeterministicFakeEmbedding(size=32)
    db = graph_es.get_db()
    if os.getenv("VECTOR_BACKEND") == "supabase":  # tests contra Postgres real: tabla limpia
        db.reset_collection()
    fuentes = {s["id"]: s for s in ingest.load_sources()}
    for norma_id, texto in TEXTOS.items():
        docs = ingest.parse_text(texto, fuentes[norma_id])
        if fuentes[norma_id].get("articulos_rango"):
            docs = ingest.filtrar_rango(docs, *fuentes[norma_id]["articulos_rango"])
        trozos = ingest.chunk(docs)
        db.add_documents(trozos, ids=ingest.chunk_ids(trozos))
    return db


class LLMSimulado:
    """Devuelve un diagnóstico JSON con todas las rutas del prompt o un texto fijo."""

    def __init__(self):
        self.prompts = []

    def __call__(self, json_mode=False):
        def responder(x, *a, **k):
            texto = x if isinstance(x, str) else x.to_string()
            self.prompts.append(texto)
            if not json_mode:
                return AIMessage(content="**Resumen**\nRespuesta simulada.\n**Requisitos**\n| Requisito | Estado |\n|---|---|\n| Pasaporte | ✅ |")
            ids = []
            if "RUTAS:" in texto:
                bloque = texto.split("RUTAS:")[1].split("PERFIL DEL USUARIO")[0]
                ids = [l.split(":")[0].strip("- ").strip() for l in bloque.strip().splitlines() if l.strip()]
            return AIMessage(content=json.dumps({
                "results": [{"case_id": i, "case_name": i, "eligible": "unknown", "why": ["motivo"],
                             "pros": ["ventaja"], "cons": ["inconveniente"], "missing": ["dato"],
                             "resumen_tabla": {"encaje": "encaje", "ventaja": "v", "inconveniente": "i"}} for i in ids],
                "ranking": ids, "recommended": {"case_id": ids[0] if ids else "", "reason": "r", "vs_others": "v"},
                "grounded": "yes", "useful": "yes",
            }))
        return RunnableLambda(responder)


@pytest.fixture
def llm_simulado(monkeypatch, indice):
    import graph_es

    sim = LLMSimulado()
    monkeypatch.setattr(graph_es, "get_llm", sim)
    return sim


@pytest.fixture
def fecha(monkeypatch):
    def fijar(f):
        monkeypatch.setenv("LEGALMIGRA_FECHA", f)
    fijar("2026-12-12")
    return fijar


def conversar(primera: str, respuestas: dict, via: str, fast: bool = True):
    """Simula una conversación completa y devuelve (perfil, nº preguntas, diagnóstico, estado final)."""
    import graph_es

    app = graph_es.build_graph()
    perfil, pregunta, n, diagnostico = {}, primera, 0, None
    while True:
        estado = {}
        for paso in app.stream({"question": pregunta, "user_profile": perfil, "fast_mode": fast}, stream_mode="updates"):
            for _, salida in paso.items():
                estado.update(salida or {})
        perfil = estado.get("user_profile", perfil)
        clave = estado.get("next_key")
        if not clave:
            return perfil, n, diagnostico, estado
        if clave == "chosen_path":
            diagnostico = estado["next_question"]
            perfil[clave] = via
        else:
            n += 1
            perfil[clave] = respuestas.get(clave, "Sí")
        pregunta = ""
