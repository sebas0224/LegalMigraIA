#define el flujo (LangGraph), conecta con tu base vectorial Chroma, y usa Ollama para 
# (1) filtrar documentos, (2) generar respuesta, (3) verificar alucinaciones.

import os
import json
from typing import TypedDict, List
from langchain_core.documents import Document
#from langchain_community.chat_models import ChatOllama
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langgraph.graph import END, StateGraph
import re

# Ollama runs locally without Docker. Default port is 11434.
# You can override with: export OLLAMA_BASE_URL="http://localhost:11434"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
# Model name as shown by: `ollama list`
# If your local model name differs, set: export OLLAMA_MODEL="<your_model_name>"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")

CASES_PATH = os.getenv("CASES_PATH", "./cases.json")


def load_cases() -> list[dict]:
    try:
        with open(CASES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("cases", [])
    except Exception:
        return []


class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[Document]
    error: str
    fast_mode: bool

    user_profile: dict
    next_question: str
    next_key: str
    waiting_for_query: bool

    # NEW: eligibility summary
    eligibility: dict


print("--- LOADING EMBEDDINGS AND CHROMA (STARTUP) ---")
_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})
_db = Chroma(persist_directory=CHROMA_PATH, embedding_function=_embeddings)

ONBOARDING_QUESTIONS = {
    "tiempo_residencia": "¿Cuánto tiempo llevas viviendo de manera continuada en España? (Ej: 2 años, 6 meses)",
    "situacion_geografica": "¿Actualmente te encuentras en España o fuera de España?",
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
}


def onboarding(state: GraphState) -> GraphState:
    """
    Onboarding ONLY collects the profile fields.
    IMPORTANT: it no longer asks '¿Cuál es tu consulta?'.
    After onboarding is complete, the graph will go to recommend_paths().
    """
    print("---ONBOARDING---")
    profile = state.get("user_profile", {}) or {}

    keys = [
        "tiempo_residencia",
        "situacion_geografica",
        "asilo_pendiente",
        "vinculos_familiares",
        "informe_integracion",
        "solvencia_economica",
        "nivel_educativo",
        "limitacion_laboral",
        "oferta_empleo",
        "situacion_empleo",
        "perfil_empleador",
        "cualificacion_profesional",
        "antecedentes_penales",
        "seguridad_salud_publica",
        "documentacion_viaje",
    ]

    next_key = None
    for key in keys:
        if key not in profile or profile[key] is None or profile[key] == "":
            next_key = key
            break

    welcome_prefix = ""
    if next_key == keys[0]:
        welcome_prefix = (
            "Bienvenido a tu asistente personal, antes de responder todas tus dudas necesito algunas informaciones. "
        )

    if next_key:
        return {
            "next_question": f"{welcome_prefix}{ONBOARDING_QUESTIONS[next_key]}",
            "next_key": next_key,
            "user_profile": profile,
            "waiting_for_query": False,
        }

    # Onboarding complete — do not ask for 'consulta' here.
    return {
        "next_question": None,
        "next_key": None,
        "user_profile": profile,
        "waiting_for_query": False,
    }


def recommend_paths(state: GraphState) -> GraphState:
    """
    After onboarding, evaluate eligibility for multiple legal paths and ask user to choose a path.
    Saves the choice into user_profile['chosen_path'] via app.py (next_key mechanism).
    """
    print("---RECOMMEND PATHS / ELIGIBILITY---")

    profile = state.get("user_profile", {}) or {}
    chosen_path = (profile.get("chosen_path") or "").strip()
    cases = load_cases()

    # If cases catalog missing, keep app working with a clear message
    if not cases:
        return {
            "eligibility": {},
            "next_question": (
                "He terminado el diagnóstico inicial, pero no encuentro el catálogo de casos (`cases.json`).\n\n"
                "Crea `cases.json` con las rutas disponibles (arraigo social, arraigo por formación, cuenta ajena, etc.) "
                "para poder recomendarte el camino más conveniente."
            ),
            "next_key": "chosen_path",
            "waiting_for_query": False,
        }

    # If user already chose, don't ask again; just continue.
    if chosen_path:
        return {"eligibility": state.get("eligibility", {})}

    llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=LLM_MODEL, format="json", temperature=0)

    profile_str = "\n".join([f"- {k}: {v}" for k, v in profile.items()]) or "(vacío)"
    cases_str = "\n".join(
        [
            f"- {c.get('id','')}: {c.get('name','')} | required_profile_fields={c.get('required_profile_fields', [])}"
            for c in cases
        ]
    )

    prompt = PromptTemplate(
        template="""
Eres un asistente experto en extranjería en España.

Con el PERFIL del usuario, evalúa la ELEGIBILIDAD para cada ruta listada.

RUTAS:
{cases_str}

PERFIL DEL USUARIO:
{profile_str}

Devuelve ÚNICAMENTE JSON válido con:
{{
  "results": [
    {{
      "case_id": "...",
      "case_name": "...",
      "eligible": "yes"|"no"|"unknown",
      "confidence": 0-1,
      "why": ["...", "..."],
      "missing": ["...", "..."]
    }}
  ],
  "recommended": {{
    "case_id": "...",
    "case_name": "...",
    "reason": "..."
  }}
}}

Reglas:
- Si faltan datos, usa eligible="unknown" y rellena missing.
- No inventes requisitos; si dudas, pon missing.
- Máximo 6 rutas en results si hay muchas.
""",
        input_variables=["cases_str", "profile_str"],
    )

    try:
        res = llm.invoke(prompt.format(cases_str=cases_str, profile_str=profile_str))
        data = json.loads(res.content) if isinstance(res.content, str) else res.content
    except Exception as e:
        print(f"Error en eligibility: {e}")
        data = {"results": [], "recommended": {}}

    results = data.get("results", []) or []
    rec = data.get("recommended", {}) or {}

    # Create user-facing summary and ask for choice
    lines = ["Diagnóstico inicial (según tus respuestas):\n"]
    for r in results:
        status = r.get("eligible", "unknown")
        icon = "✅" if status == "yes" else ("❌" if status == "no" else "❓")
        name = r.get("case_name") or r.get("case_id") or "Ruta"
        cid = r.get("case_id", "")
        lines.append(f"{icon} {name} (id: {cid})")
        why = r.get("why", []) or []
        missing = r.get("missing", []) or []
        if why:
            lines.append("  - Motivos: " + "; ".join(why[:3]))
        if missing:
            lines.append("  - Falta confirmar: " + "; ".join(missing[:3]))
        lines.append("")

    if rec.get("case_id"):
        lines.append(f"Recomendación principal: **{rec.get('case_name', rec['case_id'])}** (id: {rec['case_id']})")
        if rec.get("reason"):
            lines.append(f"Razón: {rec['reason']}")
        lines.append("")

    lines.append("¿Qué camino deseas seguir? Escribe el **id** (por ejemplo: arraigo_social).")

    return {
        "eligibility": data,
        "next_question": "\n".join(lines),
        "next_key": "chosen_path",
        "waiting_for_query": False,
    }


def prepare_question(state: GraphState) -> GraphState:
    """
    If user typed a path id (e.g., arraigo_social), that is NOT a question.
    Convert it into an automatic checklist question for RAG.
    Also, if question is empty but chosen_path exists, do the same.
    """
    print("---PREPARE QUESTION---")
    profile = state.get("user_profile", {}) or {}
    chosen = (profile.get("chosen_path") or "").strip()
    question = (state.get("question") or "").strip()

    cases = load_cases()
    case_ids = {c.get("id", "").strip() for c in cases if c.get("id")}

    # If the user input is a case id, treat it as a selection, not as a question
    if question in case_ids:
        chosen = question  # trust what user typed
        profile["chosen_path"] = chosen

    # If we still don't have chosen, nothing to do
    if not chosen:
        return {"user_profile": profile}

    # If question is empty OR question equals chosen path (selection), generate auto question
    if (not question) or (question == chosen):
        auto_q = (
            f"Genera un checklist y pasos concretos para el trámite '{chosen}' según el BOE-A-2024-24099, "
            f"adaptado al perfil del usuario. Indica requisitos, documentos, y qué datos faltan si aplica. "
            f"Responde en formato de lista con checks (✅/⬜/❓) y cita artículos relevantes."
        )
        return {"question": auto_q, "user_profile": profile}

    # Otherwise, user asked a real question; keep it
    return {"user_profile": profile}

def retrieve(state: GraphState) -> GraphState:
    print("---RETRIEVE---")
    question = state["question"]
    db = _db

    match = re.search(
        r"(art[íi]culo|disposici[oó]n(?:\s+\w+)?)\s+(\d+|[ivxlcdm]+|única)",
        question,
        re.IGNORECASE,
    )
    filter_meta = None
    if match:
        raw_type = match.group(1).lower()
        num = match.group(2).lower()

        if "art" in raw_type:
            filter_meta = f"Artículo {num.upper()}" if num.isdigit() else f"Artículo {num.capitalize()}"
        else:
            filter_meta = f"Disposición {num}"
            filter_meta = filter_meta.capitalize()

        print(f"---SMART RETRIEVAL: Normalizing search to {filter_meta}---")

    if filter_meta:
        res = db.get(where={"articulo": filter_meta})

        if not res["documents"]:
            res = db.get(where={"articulo": filter_meta.lower()})

        documents = [Document(page_content=doc, metadata=meta) for doc, meta in zip(res["documents"], res["metadatas"])]

        if len(documents) < 3:
            print("---SMART RETRIEVAL: Supplementing with vector search---")
            vector_docs = db.similarity_search(f"query: {question}", k=10)
            documents.extend(vector_docs)
    else:
        retriever = db.as_retriever(search_kwargs={"k": 10})
        documents = retriever.invoke(f"query: {question}")

    return {"documents": documents, "question": question}


def grade_documents(state: GraphState) -> GraphState:
    print("---GRADE DOCUMENTS (BATCH)---")
    question = state["question"]
    documents = state["documents"]

    if state.get("fast_mode"):
        print("---FAST MODE: Skipping document grading---")
        return {"documents": documents[:5], "question": question}

    if not documents:
        return {"documents": [], "question": question}

    llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=LLM_MODEL, format="json", temperature=0)

    docs_text = ""
    for i, d in enumerate(documents):
        clean_content = d.page_content.replace("passage: ", "", 1)[:500]
        docs_text += f"ID: {i}\nContenido: {clean_content}\n---\n"

    prompt = PromptTemplate(
        template="""Analiza la relevancia de estos documentos para la pregunta: '{question}'

Documentos recuperados:
{docs_text}

Para cada documento, decide si es relevante ('yes') o no ('no').
Responde exclusivamente con un JSON que contenga una lista de objetos con 'id' y 'score'.
Ejemplo: {{"results": [{{"id": 0, "score": "yes"}}, {{"id": 1, "score": "no"}}]}}""",
        input_variables=["question", "docs_text"],
    )

    chain = prompt | llm | JsonOutputParser()

    try:
        batch_results = chain.invoke({"question": question, "docs_text": docs_text})
        results_list = batch_results.get("results", [])

        relevant_ids = [r["id"] for r in results_list if r.get("score") == "yes"]
        filtered_docs = [documents[i] for i in relevant_ids if i < len(documents)]

        print(f"---GRADE: {len(filtered_docs)}/{len(documents)} DOCUMENTS RELEVANT---")
    except Exception as e:
        print(f"Error en batch grading: {e}. Usando todos los documentos por seguridad.")
        filtered_docs = documents[:5]

    return {"documents": filtered_docs, "question": question}


def generate(state: GraphState) -> GraphState:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    if not documents:
        return {"generation": "No se encontraron documentos relevantes para responder a la pregunta.", "documents": documents}

    context = "\n\n".join(
        [
            f"Source: {d.metadata.get('articulo', 'Unknown')}\nContent: {d.page_content.replace('passage: ', '', 1)}"
            for d in documents
        ]
    )

    llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=LLM_MODEL, temperature=0)

    profile = state.get("user_profile", {}) or {}
    profile_str = "\n".join([f"- {k.replace('_', ' ').capitalize()}: {v}" for k, v in profile.items()])

    prompt = PromptTemplate(
        template="""Eres un asistente para tareas de respuesta a preguntas basadas en el BOE-A-2024-24099.
Utiliza los siguientes fragmentos de contexto recuperado para responder a la pregunta de forma personalizada para el usuario.

PERFIL DEL USUARIO:
{profile_str}

Si no sabes la respuesta, simplemente di que no lo sabes.
Usa un máximo de tres oraciones y mantén la respuesta concisa.

IMPORTANTE: DEBES citar el número del Artículo (ej. 'Artículo 23') para cada afirmación que hagas.

Pregunta: {question}
Contexto: {context}
Respuesta:""",
        input_variables=["question", "context", "profile_str"],
    )

    chain = prompt | llm | StrOutputParser()
    generation = chain.invoke({"context": context, "question": question, "profile_str": profile_str})
    return {"generation": generation, "documents": documents}


def check_hallucinations(state: GraphState) -> GraphState:
    print("---CHECK HALLUCINATIONS AND RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    if state.get("fast_mode"):
        print("---FAST MODE: Skipping hallucinations check---")
        return {"generation": generation, "documents": documents}

    if "no se encontraron" in generation.lower() or "no puedo responder" in generation.lower():
        return {"generation": generation, "documents": documents}

    llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=LLM_MODEL, format="json", temperature=0)

    prompt = PromptTemplate(
        template="""Analiza la respuesta generada basándote en los documentos.

Documentos: {documents}
Respuesta: {generation}
Pregunta: {question}

Responde en JSON con dos campos:
1. 'grounded': 'yes' si la respuesta está respaldada por los hechos, 'no' si es alucinación.
2. 'useful': 'yes' si la respuesta responde a la pregunta de forma útil, 'no' de lo contrario.

JSON:""",
        input_variables=["generation", "documents", "question"],
    )

    chain = prompt | llm | JsonOutputParser()

    try:
        clean_docs = [d.page_content.replace("passage: ", "", 1) for d in documents]
        res = chain.invoke({"generation": generation, "documents": clean_docs, "question": question})

        if res.get("grounded") == "yes" and res.get("useful") == "yes":
            print("---DECISION: GENERATION IS GROUNDED AND USEFUL---")
            return {"generation": generation, "documents": documents}
        elif res.get("grounded") == "no":
            print("---DECISION: HALLUCINATION DETECTED---")
            return {"generation": "No puedo responder basándome estrictamente en el contexto.", "documents": documents}
        else:
            print("---DECISION: NOT USEFUL---")
            return {"generation": "La respuesta no fue útil para la pregunta.", "documents": documents}
    except Exception as e:
        print(f"Error in verification: {e}")
        return {"generation": generation, "documents": documents}


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("onboarding", onboarding)
    workflow.add_node("recommend_paths", recommend_paths)
    workflow.add_node("prepare_question", prepare_question)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("check_hallucinations", check_hallucinations)

    workflow.set_entry_point("onboarding")

    # After onboarding:
    # - if onboarding still asks something -> END
    # - else -> recommend_paths
    def decide_next_from_onboarding(state):
        if state.get("next_question"):
            return "end"
        return "recommend_paths"

    workflow.add_conditional_edges(
        "onboarding",
        decide_next_from_onboarding,
        {
            "end": END,
            "recommend_paths": "recommend_paths",
        },
    )

    # After recommend_paths:
    # - if it asks user to choose a path -> END
    # - else if there is no user question (empty) -> prepare_question (auto checklist)
    # - else -> retrieve (user asked something)
    def decide_next_from_recommend(state):
        if state.get("next_question"):
            return "end"
        q = (state.get("question") or "").strip()
        if not q:
            return "prepare_question"
        return "retrieve"

    workflow.add_conditional_edges(
        "recommend_paths",
        decide_next_from_recommend,
        {
            "end": END,
            "prepare_question": "prepare_question",
            "retrieve": "retrieve",
        },
    )

    workflow.add_edge("prepare_question", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", "check_hallucinations")
    workflow.add_edge("check_hallucinations", END)

    return workflow.compile()