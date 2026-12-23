# Define el flujo (LangGraph): detecta el trámite (extranjería, homologación de títulos o
# nacionalidad), recoge el perfil, compara las vías posibles, recupera fragmentos de la norma
# aplicable en Chroma y genera la respuesta (con verificación opcional de alucinaciones).

import json
import os
import re
from datetime import date
from functools import lru_cache
from typing import List, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import END, StateGraph

import normativa
import tramites
from llm import get_llm
from tramites import AMBITOS, ONBOARDING_QUESTIONS, load_cases, match_case  # noqa: F401 (reexportados)

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

# Texto máximo de los artículos clave: junto con el prompt y la respuesta cabe en OLLAMA_NUM_CTX=16384
MAX_CONTEXTO = int(os.getenv("MAX_CONTEXTO_CHARS", "36000"))

AVISO_LEGAL = (
    "\n\n> ℹ️ Respuesta generada por un sistema de inteligencia artificial a partir del BOE. Es orientativa: "
    "no sustituye el asesoramiento de un abogado ni la información oficial de la Administración."
)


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
    solo_claves: bool


def make_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})


@lru_cache(maxsize=1)
def get_db():
    """Chroma se abre la primera vez que se usa (los tests pueden sustituir make_embeddings)."""
    from langchain_chroma import Chroma

    print("--- LOADING EMBEDDINGS AND CHROMA ---")
    return Chroma(persist_directory=CHROMA_PATH, embedding_function=make_embeddings())


def route(state: GraphState) -> GraphState:
    """Decide el ámbito del trámite la primera vez y guarda la consulta inicial del usuario."""
    profile = state.get("user_profile") or {}
    question = (state.get("question") or "").strip()
    if not profile.get("ambito"):
        profile["ambito"] = tramites.detectar_ambito(question) or "extranjeria"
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
            sobre = {"homologacion": " sobre tu título", "nacionalidad": " sobre tu caso de nacionalidad"}
            prefix = (
                f"Antes de responderte necesito {len(keys)} datos{sobre.get(profile.get('ambito'), '')} "
                "(solo se usan durante esta sesión). "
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
        anexo = get_db().get(where={"$and": [{"norma_id": principal}, {"articulo": "Anexo"}]})
        anexo_txt = " ".join(d.replace("passage: ", "", 1) for d in anexo["documents"])[:12000]
        extra += (
            "CONTEXTO NORMATIVO:\n"
            + normativa.contexto_homologacion(profile)
            + f"\nAnexo de profesiones reguladas ({principal.replace('_', ' ')}), texto del BOE:\n{anexo_txt}\n"
            + "\nRegla: profesión regulada -> homologacion_titulo; solo nivel académico -> equivalencia_titulo; "
            "estudios sin terminar o seguir estudiando -> convalidacion_estudios.\n"
        )

    regla = tramites.vias_sugeridas_por_perfil(ambito, profile)
    if regla:
        extra += f"Según el perfil, la vía principal es '{regla}' (ya presentó la solicitud o no).\n"
        sugerido = sugerido or regla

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
  "confidence": 0-1, "why": ["..."], "pros": ["..."], "cons": ["..."], "missing": ["..."],
  "resumen_tabla": {{"encaje": "frase de 3-8 palabras", "ventaja": "3-8 palabras", "inconveniente": "3-8 palabras"}}}}],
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
    if results:
        lines.append("### Cuadro comparativo\n")
        lines.append(tabla_comparativa(results, rec.get("case_id")))
        lines.append("")
    lines.append("### Detalle de cada opción (de más a menos conveniente)\n")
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


ESTADO = {"yes": "✅ Encaja", "no": "❌ No encaja"}


def _celda(texto) -> str:
    return str(texto or "—").replace("|", "/").replace("\n", " ").strip() or "—"


def tabla_comparativa(results: List[dict], mejor: Optional[str] = None) -> str:
    """Tabla Markdown con todas las vías evaluadas (se reutiliza en el informe)."""
    filas = [
        "| # | Vía | ¿Encaja contigo? | Ventaja principal | Inconveniente principal | Te falta |",
        "|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(results, 1):
        t = r.get("resumen_tabla") or {}
        nombre = (r.get("case_name") or r["case_id"]) + (" ⭐" if r["case_id"] == mejor else "")
        estado = ESTADO.get(r.get("eligible"), "❓ Falta información")
        encaje = f"{estado}: {t['encaje']}" if t.get("encaje") else estado
        ventaja = t.get("ventaja") or (r.get("pros") or ["—"])[0]
        incon = t.get("inconveniente") or (r.get("cons") or ["—"])[0]
        falta = "; ".join((r.get("missing") or [])[:2]) or "Nada"
        filas.append(f"| {n} | {_celda(nombre)} | {_celda(encaje)} | {_celda(ventaja)} | {_celda(incon)} | {_celda(falta)} |")
    return "\n".join(filas)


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
        norma = {
            "homologacion": "la normativa de homologación aplicable",
            "nacionalidad": "el Código Civil, el RD 1004/2015 y la Orden JUS/1625/2016",
        }.get(ambito, "el Reglamento de Extranjería")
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
        claves = tramites.claves_para(chosen, profile)
        if chosen == "renovacion_tie":
            tipo = profile.get("tipo_autorizacion", "")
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


def _fragmentos(norma_id: str, articulo: str) -> List[Document]:
    res = get_db().get(where={"$and": [{"norma_id": norma_id}, {"articulo": articulo}]})
    trozos = sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda t: _chunk_order(t[0]))
    return [Document(page_content=d, metadata=md) for _, d, md in trozos]


def get_articulos(pares, max_por_articulo: int = 4) -> List[Document]:
    """Trae del índice los primeros fragmentos de los artículos indicados, en el orden pedido."""
    return [d for par in pares for d in _fragmentos(*par)[:max_por_articulo]]


def get_articulos_completos(pares, max_chars: int = MAX_CONTEXTO) -> List[Document]:
    """Trae los artículos clave completos, en orden, mientras quepan en max_chars.

    Si no caben todos: primero el principio de cada artículo (2 fragmentos), después completos los
    que enumeran la documentación a presentar y, con el espacio que quede, el resto por turnos.
    """
    articulos = [_fragmentos(*par) for par in pares]
    documentacion = [i for i, par in enumerate(pares) if tuple(par) in tramites.ARTICULOS_DOCUMENTACION]
    orden = [(i, n) for n in range(2) for i in range(len(articulos))]
    orden += [(i, n) for i in documentacion for n in range(2, len(articulos[i]))]
    orden += [(i, n) for n in range(2, max(map(len, articulos), default=0)) for i in range(len(articulos))
              if i not in documentacion]

    elegidos, usados = set(), 0
    for i, n in orden:
        if n >= len(articulos[i]):
            continue
        usados += len(articulos[i][n].page_content)
        if usados > max_chars:
            print(f"---CONTEXTO: no caben todos los artículos clave (límite {max_chars} caracteres)---")
            break
        elegidos.add((i, n))
    return [articulos[i][n] for i, n in sorted(elegidos)]


def retrieve(state: GraphState) -> GraphState:
    print("---RETRIEVE---")
    question = state["question"]
    search = state.get("search_query") or question
    profile = state.get("user_profile") or {}
    ambito = profile.get("ambito", "extranjeria")
    # Una pregunta suelta de otro trámite dentro de la conversación (p. ej. homologación en extranjería)
    otro = tramites.detectar_ambito(question)
    if otro and otro != ambito and not state.get("articulos_clave"):
        ambito = otro

    documents: List[Document] = []
    if state.get("articulos_clave"):
        pares = state["articulos_clave"]
        documents = get_articulos_completos(pares)
        print(f"---ARTÍCULOS CLAVE: {state['articulos_clave']} ({len(documents)} fragmentos)---")
    m = REF_RE.search(question)
    if m:
        if m.group(1):
            articulo = f"Artículo {m.group(1)}" + (f" {m.group(2).lower()}" if m.group(2) else "")
        else:
            articulo = f"Disposición {m.group(3).lower()} {m.group(4).lower()}"
        print(f"---SMART RETRIEVAL: {articulo}---")
        res = get_db().get(where=build_where(ambito, profile, articulo))
        documents += [Document(page_content=d, metadata=md) for d, md in zip(res["documents"], res["metadatas"])]

    # Pregunta libre después de elegir vía: se añaden también los artículos clave de esa vía
    # (pocos fragmentos de cada uno) detrás de la búsqueda semántica.
    extra_via: List[Document] = []
    chosen = profile.get("chosen_path")
    if not state.get("articulos_clave") and chosen and ambito == profile.get("ambito"):
        extra_via = get_articulos(tramites.claves_para(chosen, profile), max_por_articulo=2)

    exact = documents
    vector: List[Document] = []
    if len(exact) < 3:
        vector = get_db().similarity_search(f"query: {search}", k=10, filter=build_where(ambito, profile))
        # En transición, prioriza la norma vigente en la fecha de la consulta (sort estable)
        normas = normativa.normas_para_busqueda(ambito, profile) or []
        if normas:
            vector.sort(key=lambda d: normas.index(d.metadata["norma_id"]) if d.metadata.get("norma_id") in normas else 99)

    seen, documents = set(), []
    for d in exact + vector + extra_via:  # las referencias explícitas van primero
        if d.page_content not in seen:
            seen.add(d.page_content)
            documents.append(d)
    # Si solo hay artículos clave, no se filtran después: ya son los que regulan la vía elegida
    solo_claves = bool(state.get("articulos_clave")) and not vector
    return {"documents": documents, "question": question, "search_query": "", "articulos_clave": [],
            "solo_claves": solo_claves}


def grade_documents(state: GraphState) -> GraphState:
    print("---GRADE DOCUMENTS (BATCH)---")
    question, documents = state["question"], state["documents"]

    if state.get("solo_claves"):
        return {"documents": documents, "question": question}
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


MESES = {m: i for i, m in enumerate(
    ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
     "septiembre", "octubre", "noviembre", "diciembre"], 1)}


def fecha_en_texto(texto: str) -> Optional[date]:
    """Extrae una fecha de una respuesta libre: 15/10/2026, 2026-10-15, 'octubre de 2026' o 'hace 2 meses'."""
    t = (texto or "").lower()
    if m := re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", t):
        d, mth, y = map(int, m.groups())
        return date(y, mth, d)
    if m := re.search(r"(\d{4})-(\d{2})-(\d{2})", t):
        return date(*map(int, m.groups()))
    if m := re.search(r"(" + "|".join(MESES) + r")\s+(?:de\s+|del\s+)?(\d{4})", t):
        return date(int(m.group(2)), MESES[m.group(1)], 1)
    numeros = {"un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
               "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12}
    if m := re.search(r"hace\s+(\d+|" + "|".join(numeros) + r")\s+mes", t):
        n = int(m.group(1)) if m.group(1).isdigit() else numeros[m.group(1)]
        h = normativa.hoy()
        total = h.year * 12 + (h.month - 1) - n
        return date(total // 12, total % 12 + 1, min(h.day, 28))
    return None


def contexto_fecha_solicitud(texto: str) -> str:
    """Solo aritmética: cuánto tiempo ha pasado desde la fecha que dio el usuario.
    Los plazos legales los debe sacar el modelo del CONTEXTO (BOE)."""
    try:
        f = fecha_en_texto(texto)
    except ValueError:
        f = None
    if not f:
        return ""
    dias = (normativa.hoy() - f).days
    return (f"FECHAS (calculadas): solicitud presentada aprox. el {f:%d/%m/%Y}; han pasado {dias} días "
            f"(unos {dias // 30} meses). Compara este tiempo con los plazos que aparezcan en el CONTEXTO.")


MODELO_RE = re.compile(r"\b(modelo|formulario|impreso)\s+(?:oficial\s+)?(?:n[º°o]\.?\s*)?([A-Z]{0,3}[-‑ ]?\d{2,4})\b", re.IGNORECASE)


def quitar_modelos_inventados(texto: str, contexto: str) -> str:
    """Los números de modelo/formulario (p. ej. 'modelo 030', 'EX-17') que no aparecen en los
    fragmentos del BOE se sustituyen por 'modelo oficial': el LLM tiende a inventarlos."""
    ctx = re.sub(r"[\s‑-]+", "", contexto.lower())

    def inventado(m) -> bool:
        return re.sub(r"[\s‑-]+", "", m.group(2).lower()) not in ctx

    # "(modelo 030)" entre paréntesis e inventado: se elimina entero
    texto = re.sub(r"\s*\(" + MODELO_RE.pattern + r"\)",
                   lambda m: "" if inventado(m) else m.group(0), texto, flags=re.IGNORECASE)
    return MODELO_RE.sub(lambda m: f"{m.group(1)} oficial" if inventado(m) else m.group(0), texto)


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
    if ambito == "nacionalidad":
        hechos = contexto_fecha_solicitud(profile.get("nac_estado", ""))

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
- Si piden un checklist, usa EXACTAMENTE estas secciones, en este orden y una sola vez cada una
  (no añadas otras como "Checklist" o "Plazos clave": los plazos van en Resumen y en Pasos):

### Resumen
2-3 frases: situación del usuario, si puede hacer el trámite y lo más urgente (plazos con fechas si las conoces).

### Requisitos
| Requisito | Estado | Comentario |
|---|---|---|
| (requisito del CONTEXTO) | ✅ Cumple / ⬜ Pendiente / ❓ Falta información | (por qué, y norma y artículo) |

  Estado: "✅ Cumple" solo si el PERFIL lo confirma; "⬜ Pendiente" si aún tiene que hacerlo o aportarlo;
  "❓ Falta información" si no se sabe. Una fila por requisito; no incluyas filas de cosas que no se exigen.

### Pasos
Lista numerada, sin iconos.

### Datos que necesito
Solo los que hagan falta para ESTE trámite (omite la sección si no falta nada).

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
    generation = quitar_modelos_inventados(generation, context)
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
