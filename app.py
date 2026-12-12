import json
import os

import streamlit as st

from graph_es import build_graph as build_graph_es
import informe
import normativa

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")

st.set_page_config(page_title="LegalMigra IA", page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """<style>.source-tag{display:inline-block;padding:2px 8px;margin:2px;border-radius:10px;
    background:#eef2ff;color:#3730a3;font-size:0.8em;}</style>""",
    unsafe_allow_html=True,
)


def normas_cargadas() -> str:
    try:
        with open("sources.json", encoding="utf-8") as f:
            return "\n".join(f"- {s['cita']}" for s in json.load(f)["sources"] if os.path.exists(s["file"]))
    except Exception:
        return "- (sin sources.json)"


def reset_conversation():
    st.session_state.messages = []
    st.session_state.user_profile = {}
    st.session_state.current_onboarding_key = None
    st.session_state.eligibility = None
    st.session_state.last_answer = None


with st.sidebar:
    st.title("Configuración")
    st.markdown("### Información del sistema")
    st.info(f"**Modelo:** {OLLAMA_MODEL} (Ollama local)\n\n**Embeddings:** Multilingual E5 Large")
    st.markdown("**Normas indexadas:**\n" + normas_cargadas())
    st.caption(f"Fecha de referencia: {normativa.hoy():%d/%m/%Y}")
    fast_mode = st.checkbox("🚀 Modo rápido", value=True, help="Salta el filtrado de documentos y la verificación de alucinaciones.")
    if st.button("Nueva consulta / limpiar"):
        reset_conversation()
        st.rerun()

for key, default in (
    ("messages", []), ("user_profile", {}), ("current_onboarding_key", None),
    ("eligibility", None), ("last_answer", None),
):
    st.session_state.setdefault(key, default)

if "graph" not in st.session_state:
    with st.spinner("Inicializando motor de conocimiento..."):
        st.session_state.graph = build_graph_es()

st.title("⚖️ LegalMigra IA")
st.markdown("##### Orientación sobre extranjería y homologación de títulos universitarios en España")

with st.sidebar:
    st.divider()
    st.markdown("### Perfil del usuario")
    visibles = {k: v for k, v in st.session_state.user_profile.items() if k != "consulta_inicial"}
    if not visibles:
        st.write("No hay información recolectada aún.")
    for k, v in visibles.items():
        st.write(f"**{k.replace('hom_', '').replace('_', ' ').capitalize()}:** {v}")


def render_sources(sources):
    if sources:
        st.markdown("---\n**Fuentes consultadas:**")
        st.markdown(" ".join(f'<span class="source-tag">{s}</span>' for s in sources), unsafe_allow_html=True)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources"))

STEP_LABELS = {
    "route": "🧭 Identificando el trámite...",
    "retrieve": "🔍 Recuperando fragmentos legales...",
    "grade_documents": "⚖️ Evaluando relevancia de los documentos...",
    "generate": "✍️ Generando respuesta...",
    "check_hallucinations": "🕵️ Verificando la respuesta...",
}

if prompt := st.chat_input("¿En qué puedo ayudarte hoy? (p. ej. «quiero homologar mi título de enfermería»)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Si la última pregunta del asistente era de perfil, el texto es la respuesta a ese campo.
    question = prompt
    if st.session_state.current_onboarding_key:
        st.session_state.user_profile[st.session_state.current_onboarding_key] = prompt
        st.session_state.current_onboarding_key = None
        question = ""

    with st.chat_message("assistant"):
        placeholder = st.empty()
        result = {}
        with st.status("Procesando consulta...", expanded=True) as status:
            inputs = {"question": question, "fast_mode": fast_mode, "user_profile": st.session_state.user_profile}
            try:
                for step in st.session_state.graph.stream(inputs, stream_mode="updates"):
                    for node_name, output in step.items():
                        if node_name in STEP_LABELS:
                            st.write(STEP_LABELS[node_name])
                        result.update(output or {})
                status.update(label="✅ Procesado", state="complete", expanded=False)
            except Exception as e:
                status.update(label="❌ Error", state="error")
                st.error(f"Error al procesar la consulta: {e}")

        if result.get("user_profile") is not None:
            st.session_state.user_profile = result["user_profile"]
        if result.get("eligibility"):
            st.session_state.eligibility = result["eligibility"]

        sources = []
        if result.get("next_question"):
            full_response = result["next_question"]
            st.session_state.current_onboarding_key = result.get("next_key")
        else:
            full_response = result.get("generation", "No se pudo generar una respuesta.")
            for doc in result.get("documents") or []:
                label = f"{doc.metadata.get('norma', '')} · {doc.metadata.get('articulo', '?')}"
                if label not in sources:
                    sources.append(label)

        placeholder.markdown(full_response)
        render_sources(sources)
        st.session_state.messages.append({"role": "assistant", "content": full_response, "sources": sources})
        if not result.get("next_question") and result.get("generation"):
            st.session_state.last_answer = {"text": full_response, "sources": sources}

# Informe descargable: disponible cuando ya hay una respuesta sobre la vía elegida
if st.session_state.last_answer:
    st.divider()
    st.markdown("#### 📄 Informe de tu consulta")
    st.caption("Incluye tus datos, los caminos posibles, la vía elegida con requisitos y pasos, y las fuentes.")
    md_report = informe.build_report_md(
        st.session_state.user_profile,
        st.session_state.eligibility,
        st.session_state.last_answer["text"],
        st.session_state.last_answer["sources"],
        normativa.hoy(),
    )
    nombre = f"informe_legalmigra_{normativa.hoy():%Y%m%d}"
    c1, c2 = st.columns(2)
    c1.download_button("Descargar informe (HTML, para imprimir o guardar en PDF)", informe.to_html(md_report),
                       file_name=f"{nombre}.html", mime="text/html", use_container_width=True)
    c2.download_button("Descargar informe (Markdown)", md_report,
                       file_name=f"{nombre}.md", mime="text/markdown", use_container_width=True)
    with st.expander("Ver informe"):
        st.markdown(md_report)
