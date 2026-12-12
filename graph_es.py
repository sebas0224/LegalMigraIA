# Define el flujo (LangGraph): detecta el trámite (extranjería u homologación de títulos),
# recoge el perfil, recomienda una vía, recupera fragmentos de la norma aplicable en Chroma
# y genera la respuesta con Ollama (con verificación opcional de alucinaciones).

import json
import os
import re
from functools import lru_cache
from typing import List, Optional, TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

import normativa

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
CASES_PATH = os.getenv("CASES_PATH", "./cases.json")

AVISO_LEGAL = (
    "\n\n> ℹ️ Orientación informativa generada a partir del BOE; no sustituye el asesoramiento "
    "de un abogado ni la información oficial de la Administración."
)


def load_cases(ambito: Optional[str] = None) -> list[dict]:
    try:
        with open(CASES_PATH, "r", encoding="utf-8") as f:
            cases = json.load(f).get("cases", [])
    except Exception:
        return []
    if ambito:
        cases = [c for c in cases if c.get("ambito", "extranjeria") == ambito]
    return cases


def match_case(text: str, cases: list[dict]) -> Optional[str]:
    """Caso cuyas señales aparecen más veces en el texto (None si ninguna)."""
    t = (text or "").lower()
    best, best_hits = None, 0
    for c in cases:
        terms = [x.lower() for x in c.get("signals", [])] + c["id"].split("_")
        hits = sum(1 for term in terms if len(term) > 2 and term in t)
        if hits > best_hits:
            best, best_hits = c["id"], hits
    return best


class GraphState(TypedDict, total=False):
    search_query: str
    question: str
    generation: str
    documents: List[Document]
    error: str
    fast_mode: bool
    user_profile: dict
    next_question: Optional[str]
    next_key: Optional[str]
    waiting_for_query: bool
    eligibility: dict
    articulos_clave: List


print("--- LOADING EMBEDDINGS AND CHROMA (STARTUP) ---")
_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})
_db = Chroma(persist_directory=CHROMA_PATH, embedding_function=_embeddings)


@lru_cache(maxsize=2)
def get_llm(json_mode: bool = False) -> ChatOllama:
    kwargs = {"format": "json"} if json_mode else {}
    # Ollama usa por defecto una ventana de contexto pequeña: con varios artículos + perfil
    # el prompt se recorta y la respuesta sale cortada o mezclada.
    return ChatOllama(
        base_url=OLLAMA_BASE_URL, model=LLM_MODEL, temperature=0,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")), **kwargs,
    )


# ---------------------------------------------------------------------------
# Preguntas de perfil por ámbito
# ---------------------------------------------------------------------------
ONBOARDING_QUESTIONS = {
    "extranjeria": {
        "tiempo_residencia": "¿Cuánto tiempo llevas viviendo de manera continuada en España? (Ej: 2 años, 6 meses)",
        "situacion_geografica": "¿Actualmente te encuentras en España o fuera de España?",
        "tipo_autorizacion": "¿Qué autorización de residencia tienes ahora y cuándo caduca tu TIE? (Ej: residencia temporal no lucrativa, reagrupación familiar, trabajo por cuenta ajena, cuenta propia, arraigo, estudiante, larga duración… o 'ninguna')",
        "asilo_pendiente": "¿Tienes algún trámite de asilo o protección internacional pendiente? (Sí/No)",
        "vinculos_familiares": "¿Tienes cónyuge, pareja registrada o familiares de primer grado que sean residentes legales en España? (Sí/No)",
        "informe_integracion": "¿Cuentas con un informe favorable de integración social emitido por tu Comunidad Autónoma? (Sí/No)",
        "solvencia_economica": "¿Puedes demostrar que tienes medios económicos equivalentes al 100% del IPREM o que tus familiares los tienen? (Sí/No)",
        "nivel_educativo": "¿Estás matriculado o te comprometes a cursar Bachillerato, FP, certificados profesionales de nivel 2 o 3, o formaciones promovidas por SEPE?",
        "limitacion_laboral": "Si estudias, ¿tu trabajo será máximo 30 horas semanales? (Sí/No)",
        "oferta_empleo": "¿Tienes una oferta de empleo en España con contrato firmado que cumpla el SMI? (Sí/No)",
        "situacion_empleo": "¿El puesto de trabajo está en el catálogo de ocupaciones de difícil cobertura o el empleador tiene certificado del SEPE? (Sí/No)",
        "perfil_empleador": "¿El empleador está al corriente de obligaciones tributarias y de Seguridad Social? (Sí/No)",
        "cualificacion_profesional": "¿Posees la titulación o capacitación legal requerida para la profesión específica del contrato? (Sí/No)",
        "antecedentes_penales": "¿Tienes antecedentes penales en España o en tu país de residencia de los últimos 5 años? (Sí/No)",
        "seguridad_salud_publica": "¿Representas algún riesgo para la seguridad, orden público o salud pública? (Sí/No)",
        "documentacion_viaje": "¿Posees un pasaporte o título de viaje válido y en vigor? (Sí/No)",
    },
    "homologacion": {
        "hom_titulo": "¿Qué título universitario tienes (Grado/licenciatura, Máster o Doctorado), de qué carrera y en qué país lo obtuviste? ¿Lo terminaste o son estudios parciales?",
        "hom_objetivo": "¿Para qué lo necesitas? (a) ejercer una profesión regulada en España (médico, enfermería, ingeniería, maestro, abogacía…), (b) que se reconozca tu nivel académico (oposiciones, empleo, doctorado…), o (c) continuar los estudios en una universidad española.",
        "hom_idioma": "¿Tu país tiene el español como lengua oficial? Si no, ¿tienes un certificado de español B2 o superior (DELE, SIELE…)?",
        "hom_solicitud_previa": "¿Ya presentaste antes una solicitud de homologación o equivalencia de este título? Si es así, ¿en qué fecha?",
        "hom_preferente": "¿Estás en alguna de estas situaciones? Refugio o razones humanitarias, protección temporal, precontrato de trabajo altamente cualificado o de investigación, o admisión en un Máster oficial en España. (Indica cuál o escribe 'ninguna')",
    },
}

# Artículos del RD 1155/2024 que regulan la renovación según el tipo de autorización.
# El orden importa: se usa la primera coincidencia.
RENOVACION_ARTICULOS = [
    (("larga duración-ue", "larga duracion-ue", "larga duración ue", "ue de larga"), ["Artículo 178", "Artículo 209"]),
    (("larga duración", "larga duracion", "permanente"), ["Artículo 185", "Artículo 209"]),
    (("no lucrativa",), ["Artículo 64", "Artículo 209"]),
    (("reagrupa", "familiar"), ["Artículo 71", "Artículo 209"]),
    (("cuenta propia", "autónom", "autonom"), ["Artículo 86", "Artículo 87", "Artículo 209"]),
    (("temporada",), ["Artículo 112", "Artículo 209"]),
    (("cuenta ajena", "trabajo", "arraigo"), ["Artículo 80", "Artículo 81", "Artículo 209"]),
]


def articulos_renovacion(tipo: str) -> List[str]:
    t = (tipo or "").lower()
    for claves, arts in RENOVACION_ARTICULOS:
        if any(k in t for k in claves):
            return arts
    return ["Artículo 209"]


HOMOLOGACION_RE = re.compile(
    r"homolog|equivalen|convalid|t[ií]tulo universitario|naric|aneca|meces|"
    r"1074/2026|889/2022|reconocimiento (?:del|de mi) t[ií]tulo|profesi[oó]n regulada",
    re.IGNORECASE,
)


def route(state: GraphState) -> GraphState:
    """Decide el ámbito del trámite la primera vez y guarda la consulta inicial del usuario."""
    profile = state.get("user_profile") or {}
    question = (state.get("question") or "").strip()
    if not profile.get("ambito"):
        profile["ambito"] = "homologacion" if HOMOLOGACION_RE.search(question) else "extranjeria"
        if question:
            profile["consulta_inicial"] = question
        print(f"---ROUTE: ámbito = {profile['ambito']}---")
    return {"user_profile": profile}


def onboarding(state: GraphState) -> GraphState:
    """Pide, de una en una, las respuestas de perfil que faltan para el ámbito detectado."""
    print("---ONBOARDING---")
    profile = state.get("user_profile") or {}
    questions = ONBOARDING_QUESTIONS[profile.get("ambito", "extranjeria")]
    keys = list(questions)

    next_key = next((k for k in keys if not profile.get(k)), None)
    if next_key:
        prefix = ""
        if next_key == keys[0]:
            prefix = (
                "Bienvenido. Antes de responderte necesito unos datos"
                + (" sobre tu título. " if profile.get("ambito") == "homologacion" else ". ")
            )
        return {
            "next_question": prefix + questions[next_key],
            "next_key": next_key,
            "user_profile": profile,
            "waiting_for_query": False,
        }
    return {"next_question": None, "next_key": None, "user_profile": profile, "waiting_for_query": False}


def recommend_paths(state: GraphState) -> GraphState:
    """Evalúa la elegibilidad para las vías del ámbito y pide al usuario que elija una."""
    print("---RECOMMEND PATHS / ELIGIBILITY---")
    profile = state.get("user_profile") or {}
    ambito = profile.get("ambito", "extranjeria")
    cases = load_cases(ambito)

    if not cases:
        return {
            "eligibility": {},
            "next_question": "No encuentro el catálogo de casos (`cases.json`) para este trámite.",
            "next_key": "chosen_path",
            "waiting_for_query": False,
        }

    chosen = (profile.get("chosen_path") or "").strip().strip("`").lower()
    if chosen:
        ids = {c["id"]: c for c in cases}
        match = chosen if chosen in ids else next(
            (cid for cid, c in ids.items() if chosen in c["name"].lower() or cid.split("_")[0] in chosen), None
        )
        if match:
            profile["chosen_path"] = match
            return {"eligibility": state.get("eligibility", {}), "user_profile": profile}
        profile.pop("chosen_path", None)
        opciones = "\n".join(f"- `{c['id']}`: {c['name']}" for c in cases)
        return {
            "next_question": f"No reconozco esa opción. Escribe uno de estos ids:\n{opciones}",
            "next_key": "chosen_path",
            "user_profile": profile,
            "waiting_for_query": False,
        }

    profile_str = "\n".join(
        f"- {k}: {v}" for k, v in profile.items() if k not in ("ambito", "consulta_inicial")
    ) or "(vacío)"
    consulta = profile.get("consulta_inicial", "")
    sugerido = match_case(consulta, cases)
    cases_str = "\n".join(
        f"- {c['id']}: {c['name']} | required_profile_fields={c.get('required_profile_fields', [])}" for c in cases
    )
    extra = ""
    if consulta:
        extra += f"\nCONSULTA DEL USUARIO: «{consulta}»\n"
    if sugerido:
        extra += (
            f"Su consulta parece relacionada con la ruta '{sugerido}'. Si la consulta describe su situación "
            "actual y no lo que quiere tramitar, decide según el perfil.\n"
        )
    if ambito == "homologacion":
        principal = normativa.norma_principal(profile)
        anexo = _db.get(where={"$and": [{"norma_id": principal}, {"articulo": "Anexo"}]})
        anexo_txt = " ".join(d.replace("passage: ", "", 1) for d in anexo["documents"])[:12000]
        extra += (
            "CONTEXTO NORMATIVO:\n"
            + normativa.contexto_homologacion(profile)
            + f"\nAnexo de profesiones reguladas ({principal.replace('_', ' ')}), texto del BOE:\n{anexo_txt}\n"
            + "\nRegla: profesión regulada -> homologacion_titulo; solo nivel académico -> equivalencia_titulo; "
            "estudios sin terminar o seguir estudiando -> convalidacion_estudios.\n"
        )

    prompt = PromptTemplate(
        template="""Eres un asistente experto en trámites en España.
Con el PERFIL del usuario, evalúa la ELEGIBILIDAD para cada ruta listada.
{extra}
RUTAS:
{cases_str}

PERFIL DEL USUARIO:
{profile_str}

Devuelve ÚNICAMENTE JSON válido con:
{{"results": [{{"case_id": "...", "case_name": "...", "eligible": "yes"|"no"|"unknown",
  "confidence": 0-1, "why": ["..."], "pros": ["..."], "cons": ["..."], "missing": ["..."]}}],
  "ranking": ["case_id de la mejor opción", "segunda", "..."],
  "recommended": {{"case_id": "...", "case_name": "...", "reason": "...",
                   "vs_others": "por qué es mejor que las demás opciones viables"}}}}

Reglas:
- Evalúa TODAS las rutas y ordénalas en "ranking" de más a menos conveniente para este usuario.
- "why": motivos concretos basados en los datos del perfil (no escribas "todos los campos presentes").
- "pros"/"cons": ventajas e inconvenientes de esa vía para este usuario (plazos, requisitos, qué permite).
- Escribe todo en español, con frases cortas para el usuario (no nombres de campos como informe_integracion).
- Si faltan datos, usa eligible="unknown" y rellena missing.
- No inventes requisitos; si dudas, pon missing.
""",
        input_variables=["cases_str", "profile_str", "extra"],
    )

    try:
        res = get_llm(json_mode=True).invoke(prompt.format(cases_str=cases_str, profile_str=profile_str, extra=extra))
        data = json.loads(res.content) if isinstance(res.content, str) else res.content
    except Exception as e:
        print(f"Error en eligibility: {e}")
        data = {"results": [], "recommended": {}}

    valid_ids = {c["id"] for c in cases}
    results = [r for r in (data.get("results") or []) if r.get("case_id") in valid_ids]
    rec = data.get("recommended") or {}
    if sugerido and rec.get("case_id") not in valid_ids:
        rec = {"case_id": sugerido, "case_name": next(c["name"] for c in cases if c["id"] == sugerido)}

    # Ordena según el ranking del modelo; las rutas que no aparezcan van al final
    ranking = [cid for cid in (data.get("ranking") or []) if cid in valid_ids]
    if rec.get("case_id") in valid_ids and rec["case_id"] not in ranking:
        ranking.insert(0, rec["case_id"])
    orden = {cid: i for i, cid in enumerate(ranking)}
    results.sort(key=lambda r: orden.get(r["case_id"], 99))
    data["results"], data["ranking"] = results, [r["case_id"] for r in results]

    lines = ["**Diagnóstico inicial** (según tus respuestas)\n"]
    if ambito == "homologacion":
        lines.append(f"🗓️ {normativa.contexto_temporal(profile)}\n")
    lines.append("### Opciones posibles (de más a menos conveniente)\n")
    for n, r in enumerate(results, 1):
        icon = {"yes": "✅", "no": "❌"}.get(r.get("eligible"), "❓")
        lines.append(f"**{n}. {icon} {r.get('case_name') or r['case_id']}** (id: `{r['case_id']}`)")
        for label, key in (("Por qué", "why"), ("Ventajas", "pros"), ("Inconvenientes", "cons"), ("Falta confirmar", "missing")):
            if r.get(key):
                lines.append(f"  - {label}: " + "; ".join(r[key][:3]))
        lines.append("")
    if rec.get("case_id") in valid_ids:
        lines.append(f"### ⭐ Mejor opción: {rec.get('case_name', rec['case_id'])} (id: `{rec['case_id']}`)")
        if rec.get("reason"):
            lines.append(rec["reason"])
        if rec.get("vs_others"):
            lines.append(f"\n**Frente a las demás:** {rec['vs_others']}")
        lines.append("")
    ejemplo = rec.get("case_id") if rec.get("case_id") in valid_ids else cases[0]["id"]
    lines.append(f"¿Qué camino deseas seguir? Escribe el **id** (por ejemplo: `{ejemplo}`).")

    return {"eligibility": data, "next_question": "\n".join(lines), "next_key": "chosen_path", "waiting_for_query": False}


def prepare_question(state: GraphState) -> GraphState:
    """Convierte la elección de vía en una pregunta para el RAG, incluyendo la consulta inicial."""
    print("---PREPARE QUESTION---")
    profile = state.get("user_profile") or {}
    chosen = (profile.get("chosen_path") or "").strip()
    question = (state.get("question") or "").strip()
    ambito = profile.get("ambito", "extranjeria")
    case_ids = {c["id"] for c in load_cases(ambito)}

    if question in case_ids:
        chosen = profile["chosen_path"] = question
    if not chosen:
        return {"user_profile": profile}

    if not question or question == chosen:
        case = next((c for c in load_cases(ambito) if c["id"] == chosen), {"name": chosen, "signals": []})
        norma = "la normativa de homologación aplicable" if ambito == "homologacion" else "el Reglamento de Extranjería"
        inicial = profile.pop("consulta_inicial", "")
        auto_q = (
            f"Genera un checklist y pasos concretos para el trámite «{case['name']}» según {norma}, "
            "adaptado al perfil del usuario. Indica requisitos, documentos, plazos y qué datos faltan si aplica. "
            "Responde SOLO sobre este trámite."
        )
        search = f"{case['name']}: requisitos, documentación, plazos y procedimiento. {' '.join(case.get('signals', []))}"
        if inicial:
            # Puede ser una pregunta o una descripción de su situación: se usa como contexto,
            # pero la búsqueda sigue centrada en el trámite elegido.
            auto_q += f" Lo que el usuario escribió al empezar (úsalo como contexto): «{inicial}»."
            if match_case(inicial, load_cases(ambito)) in (None, chosen):
                search = f"{inicial}. {search}"
        claves: List = []
        if ambito == "homologacion":
            claves = normativa.articulos_clave(chosen, profile)
        if chosen == "renovacion_tie":
            tipo = profile.get("tipo_autorizacion", "")
            claves = [("RD_1155_2024", a) for a in articulos_renovacion(tipo)]
            auto_q += (
                f" El usuario tiene esta autorización: «{tipo or 'no indicada'}». Usa SOLO los artículos de renovación "
                f"que correspondan a ese tipo ({', '.join(a for _, a in claves)}); no apliques reglas de otros tipos de autorización."
            )
        return {
            "question": auto_q, "search_query": search, "user_profile": profile,
            "articulos_clave": claves,
        }
    return {"user_profile": profile}


# ---------------------------------------------------------------------------
# Recuperación
# ---------------------------------------------------------------------------
ORDINALES = (
    "única|primera|segunda|tercera|cuarta|quinta|sexta|séptima|octava|novena|décima|undécima|duodécima"
)
REF_RE = re.compile(
    rf"art[íi]culo\s+(\d+)(?:\s+(bis|ter))?|disposici[oó]n\s+(adicional|transitoria|derogatoria|final)\s+({ORDINALES})",
    re.IGNORECASE,
)


def build_where(ambito: str, profile: dict, articulo=None) -> dict:
    conds = [{"ambito": ambito}]
    normas = normativa.normas_para_busqueda(ambito, profile)
    if normas:
        conds.append({"norma_id": {"$in": normas}})
    if isinstance(articulo, list):
        conds.append({"articulo": {"$in": articulo}})
    elif articulo:
        conds.append({"articulo": articulo})
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _chunk_order(chunk_id: str) -> int:
    try:
        return int(chunk_id.rsplit("::", 1)[-1])
    except ValueError:
        return 0


def get_articulos(pares, max_por_articulo: int = 4) -> List[Document]:
    """Trae del índice los fragmentos de los artículos indicados, en el orden pedido."""
    docs: List[Document] = []
    for norma_id, articulo in pares:
        res = _db.get(where={"$and": [{"norma_id": norma_id}, {"articulo": articulo}]})
        trozos = sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda t: _chunk_order(t[0]))
        docs += [Document(page_content=d, metadata=md) for _, d, md in trozos[:max_por_articulo]]
    return docs


def retrieve(state: GraphState) -> GraphState:
    print("---RETRIEVE---")
    question = state["question"]
    search = state.get("search_query") or question
    profile = state.get("user_profile") or {}
    ambito = profile.get("ambito", "extranjeria")
    # Una pregunta suelta sobre homologación dentro de una conversación de extranjería
    if ambito != "homologacion" and HOMOLOGACION_RE.search(question):
        ambito = "homologacion"

    documents: List[Document] = []
    if state.get("articulos_clave"):
        pares = state["articulos_clave"]
        # Pocos artículos -> se traen completos; muchos -> los primeros fragmentos de cada uno
        documents = get_articulos(pares, max_por_articulo=6 if len(pares) <= 4 else 4)
        print(f"---ARTÍCULOS CLAVE: {state['articulos_clave']} ({len(documents)} fragmentos)---")
    m = REF_RE.search(question)
    if m:
        if m.group(1):
            articulo = f"Artículo {m.group(1)}" + (f" {m.group(2).lower()}" if m.group(2) else "")
        else:
            articulo = f"Disposición {m.group(3).lower()} {m.group(4).lower()}"
        print(f"---SMART RETRIEVAL: {articulo}---")
        res = _db.get(where=build_where(ambito, profile, articulo))
        documents += [Document(page_content=d, metadata=md) for d, md in zip(res["documents"], res["metadatas"])]

    exact = documents
    vector: List[Document] = []
    if len(exact) < 3:
        vector = _db.similarity_search(f"query: {search}", k=10, filter=build_where(ambito, profile))
        # En transición, prioriza la norma vigente en la fecha de la consulta (sort estable)
        normas = normativa.normas_para_busqueda(ambito, profile) or []
        if normas:
            vector.sort(key=lambda d: normas.index(d.metadata["norma_id"]) if d.metadata.get("norma_id") in normas else 99)

    seen, documents = set(), []
    for d in exact + vector:  # las referencias explícitas van primero
        if d.page_content not in seen:
            seen.add(d.page_content)
            documents.append(d)
    return {"documents": documents, "question": question, "search_query": "", "articulos_clave": []}


def grade_documents(state: GraphState) -> GraphState:
    print("---GRADE DOCUMENTS (BATCH)---")
    question, documents = state["question"], state["documents"]

    if state.get("fast_mode"):
        return {"documents": documents[:24], "question": question}
    if not documents:
        return {"documents": [], "question": question}

    docs_text = "".join(
        f"ID: {i}\nContenido: {d.page_content.replace('passage: ', '', 1)[:500]}\n---\n" for i, d in enumerate(documents)
    )
    prompt = PromptTemplate(
        template="""Analiza la relevancia de estos documentos para la pregunta: '{question}'

Documentos recuperados:
{docs_text}

Para cada documento, decide si es relevante ('yes') o no ('no').
Responde exclusivamente con un JSON: {{"results": [{{"id": 0, "score": "yes"}}, {{"id": 1, "score": "no"}}]}}""",
        input_variables=["question", "docs_text"],
    )
    try:
        out = (prompt | get_llm(json_mode=True) | JsonOutputParser()).invoke({"question": question, "docs_text": docs_text})
        ids = [r["id"] for r in out.get("results", []) if r.get("score") == "yes"]
        filtered = [documents[i] for i in ids if isinstance(i, int) and i < len(documents)]
        print(f"---GRADE: {len(filtered)}/{len(documents)} DOCUMENTS RELEVANT---")
    except Exception as e:
        print(f"Error en batch grading: {e}. Usando los primeros documentos.")
        filtered = documents[:6]
    return {"documents": filtered or documents[:3], "question": question}


def _source_label(d: Document) -> str:
    return f"{d.metadata.get('norma', d.metadata.get('source', ''))} · {d.metadata.get('articulo', '?')}"


def generate(state: GraphState) -> GraphState:
    print("---GENERATE---")
    question, documents = state["question"], state["documents"]
    profile = state.get("user_profile") or {}
    ambito = profile.get("ambito", "extranjeria")

    if not documents:
        return {"generation": "No se encontraron documentos relevantes para responder a la pregunta.", "documents": documents}

    context = "\n\n".join(
        f"Fuente: {_source_label(d)}\nContenido: {d.page_content.replace('passage: ', '', 1)}" for d in documents
    )
    profile_str = "\n".join(
        f"- {k.replace('_', ' ').capitalize()}: {v}" for k, v in profile.items() if k not in ("ambito", "consulta_inicial")
    )
    if any(d.metadata.get("ambito") == "homologacion" for d in documents):
        ambito = "homologacion"
    hechos = normativa.contexto_homologacion(profile) if ambito == "homologacion" else ""

    prompt = PromptTemplate(
        template="""Eres un asistente de orientación sobre trámites en España. Fecha de hoy: {fecha}.
Responde SOLO con la información del CONTEXTO (y la norma aplicable indicada); si no está, dilo.

{hechos}

PERFIL DEL USUARIO:
{profile_str}

Instrucciones:
- Cita la norma y el artículo de cada afirmación (ej. "RD 1074/2026, Artículo 12"), solo si aparece en el CONTEXTO.
- No mezcles trámites distintos: responde únicamente a lo que se pregunta.
- Antes de usar un artículo, comprueba que regula la situación concreta del usuario (tipo de autorización,
  tiempo de residencia); si es de otro supuesto, no lo uses.
- No inventes números de modelos oficiales, formularios ni tasas que no aparezcan en el CONTEXTO.
- Incluye TODOS los plazos que aparezcan en el CONTEXTO para el trámite (antes y después de una
  caducidad, prórrogas, consecuencias de presentarlo tarde).
- Si hay fragmentos de dos normas con contenido distinto, explica cuál aplica al usuario según la fecha.
- Si piden un checklist, divide la respuesta en:
  0) "Resumen": 2-3 frases con la situación del usuario, si puede hacer el trámite y lo más urgente (plazos).
  1) "Requisitos": ✅ solo si el PERFIL confirma que lo cumple, ⬜ si aún tiene que hacerlo o aportarlo,
     ❓ si falta información para saberlo.
  2) "Pasos": lista numerada, sin iconos.
  3) "Datos que necesito": solo los que hagan falta para ESTE trámite (omite la sección si no falta nada).
- Si no piden un checklist, responde en un máximo de 6 frases.

Pregunta: {question}
CONTEXTO:
{context}

Respuesta:""",
        input_variables=["question", "context", "profile_str", "hechos", "fecha"],
    )
    generation = (prompt | get_llm() | StrOutputParser()).invoke(
        {
            "context": context,
            "question": question,
            "profile_str": profile_str or "(sin datos)",
            "hechos": hechos,
            "fecha": normativa.hoy().strftime("%d/%m/%Y"),
        }
    )
    return {"generation": generation, "documents": documents}


def check_hallucinations(state: GraphState) -> GraphState:
    print("---CHECK HALLUCINATIONS AND RELEVANCE---")
    question, documents, generation = state["question"], state["documents"], state["generation"]

    if state.get("fast_mode") or "no se encontraron" in generation.lower():
        return {"generation": generation + AVISO_LEGAL, "documents": documents}

    profile = state.get("user_profile") or {}
    hechos = normativa.contexto_homologacion(profile) if profile.get("ambito") == "homologacion" else ""
    prompt = PromptTemplate(
        template="""Analiza la respuesta generada basándote en los documentos y hechos.

Norma aplicable: {hechos}
Documentos: {documents}
Respuesta: {generation}
Pregunta: {question}

Responde en JSON: {{"grounded": "yes"|"no", "useful": "yes"|"no"}}""",
        input_variables=["generation", "documents", "question", "hechos"],
    )
    try:
        clean = [d.page_content.replace("passage: ", "", 1) for d in documents]
        res = (prompt | get_llm(json_mode=True) | JsonOutputParser()).invoke(
            {"generation": generation, "documents": clean, "question": question, "hechos": hechos}
        )
        if res.get("grounded") == "no":
            print("---DECISION: HALLUCINATION DETECTED---")
            generation = (
                "⚠️ No he podido verificar esta respuesta con el texto de la norma; revísala con cuidado.\n\n" + generation
            )
    except Exception as e:
        print(f"Error in verification: {e}")
    return {"generation": generation + AVISO_LEGAL, "documents": documents}


def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("route", route)
    workflow.add_node("onboarding", onboarding)
    workflow.add_node("recommend_paths", recommend_paths)
    workflow.add_node("prepare_question", prepare_question)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("check_hallucinations", check_hallucinations)

    workflow.set_entry_point("route")
    workflow.add_edge("route", "onboarding")
    workflow.add_conditional_edges(
        "onboarding",
        lambda s: "end" if s.get("next_question") else "recommend_paths",
        {"end": END, "recommend_paths": "recommend_paths"},
    )

    def decide_next_from_recommend(state):
        if state.get("next_question"):
            return "end"
        q = (state.get("question") or "").strip()
        chosen = ((state.get("user_profile") or {}).get("chosen_path") or "").strip()
        return "prepare_question" if (not q or q == chosen) else "retrieve"

    workflow.add_conditional_edges(
        "recommend_paths",
        decide_next_from_recommend,
        {"end": END, "prepare_question": "prepare_question", "retrieve": "retrieve"},
    )
    workflow.add_edge("prepare_question", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", "check_hallucinations")
    workflow.add_edge("check_hallucinations", END)
    return workflow.compile()
