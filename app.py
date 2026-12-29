try:  # carga .env si existe (antes de importar módulos que leen la configuración)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import json
import os

import streamlit as st

import informe
import llm
import mailer
import normativa
import vectorstore
from graph_es import AMBITOS, ONBOARDING_QUESTIONS, build_graph as build_graph_es

st.set_page_config(page_title="LegalMigra IA", page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """<style>.source-tag{display:inline-block;padding:2px 8px;margin:2px;border-radius:10px;
    background:#eef2ff;color:#3730a3;font-size:0.8em;}</style>""",
    unsafe_allow_html=True,
)

AVISO_IA = (
    "🤖 **Estás hablando con un asistente de inteligencia artificial, no con una persona.** "
    "Te orienta a partir de las normas publicadas en el BOE, pero puede equivocarse: sus respuestas "
    "no sustituyen el asesoramiento de un abogado/a ni la información oficial de la Administración."
)
BIENVENIDA = (
    "Hola, soy **LegalMigra IA**, un asistente de inteligencia artificial. Puedo orientarte sobre "
    "**extranjería** (autorizaciones, renovaciones, estancia por estudios…), **homologación de títulos "
    "universitarios** y **nacionalidad española**.\n\nCuéntame qué necesitas. No incluyas datos de salud "
    "ni de antecedentes penales: no hacen falta."
)


@st.cache_data(ttl=3600)
def normas_cargadas() -> str:
    try:
        with open("sources.json", encoding="utf-8") as f:
            fuentes = json.load(f)["sources"]
        if vectorstore.backend() == "supabase":  # en la web no están los PDF: se consulta la base
            from graph_es import get_db

            indexadas = set(get_db().normas_indexadas())
            fuentes = [s for s in fuentes if s["id"] in indexadas]
        else:
            fuentes = [s for s in fuentes if os.path.exists(s["file"])]
        return "\n".join(f"- {s['cita']}" for s in fuentes) or "- (ninguna)"
    except Exception:
        return "- (no se pudo consultar)"


def reset_conversation():
    st.session_state.messages = [{"role": "assistant", "content": BIENVENIDA}]
    st.session_state.user_profile = {}
    st.session_state.current_onboarding_key = None
    st.session_state.eligibility = None
    st.session_state.last_answer = None


for key, default in (
    ("messages", [{"role": "assistant", "content": BIENVENIDA}]), ("user_profile", {}),
    ("current_onboarding_key", None), ("eligibility", None), ("last_answer", None), ("consent", False),
):
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.title("Configuración")
    st.info(f"**Modelo:** {llm.describe()}\n\n**Embeddings:** {vectorstore.describe_embeddings()}")
    st.markdown("**Normas indexadas:**\n" + normas_cargadas())
    st.caption(f"Fecha de referencia: {normativa.hoy():%d/%m/%Y}")
    fast_mode = st.checkbox("🚀 Modo rápido", value=True, help="Salta el filtrado de documentos y la verificación de alucinaciones.")
    if st.button("Nueva consulta / borrar mis datos"):
        reset_conversation()
        st.rerun()

st.title("⚖️ LegalMigra IA")
st.markdown("##### Orientación sobre extranjería, homologación de títulos y nacionalidad en España")
st.info(AVISO_IA)

# --- Consentimiento previo (RGPD) -------------------------------------------------------
if not st.session_state.consent:
    with st.expander("📄 Política de privacidad (léela antes de empezar)", expanded=False):
        try:
            st.markdown(open("PRIVACIDAD.md", encoding="utf-8").read())
        except FileNotFoundError:
            st.warning("Falta el archivo PRIVACIDAD.md")
    acepto = st.checkbox(
        "He leído la política de privacidad, entiendo que hablo con un sistema de IA y acepto que mis respuestas "
        "se usen solo durante esta sesión para orientarme.",
        key="acepto_privacidad",
    )
    if st.button("Empezar", type="primary", disabled=not acepto, key="empezar"):
        st.session_state.consent = True
        st.rerun()
    st.stop()

if "graph" not in st.session_state:
    with st.spinner("Inicializando motor de conocimiento..."):
        st.session_state.graph = build_graph_es()

with st.sidebar:
    st.divider()
    st.markdown("### Tus datos en esta sesión")
    perfil = st.session_state.user_profile
    if perfil.get("ambito"):
        st.write(f"**Trámite:** {AMBITOS.get(perfil['ambito'], perfil['ambito'])}")
    etiquetas = {k: q.split("?")[0].lstrip("¿") for qs in ONBOARDING_QUESTIONS.values() for k, q in qs.items()}
    visibles = {k: v for k, v in perfil.items() if k not in ("consulta_inicial", "ambito")}
    if not visibles:
        st.write("Todavía no has dado ningún dato.")
    for k, v in visibles.items():
        st.write(f"**{etiquetas.get(k, k.replace('_', ' ').capitalize())}:** {v}")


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
    "recommend_paths": "🧩 Comparando las vías posibles...",
    "retrieve": "🔍 Recuperando fragmentos legales...",
    "grade_documents": "⚖️ Evaluando relevancia de los documentos...",
    "generate": "✍️ Generando respuesta...",
    "check_hallucinations": "🕵️ Verificando la respuesta...",
}

if prompt := st.chat_input("¿En qué puedo ayudarte? (p. ej. «quiero renovar mi TIE» o «presenté la nacionalidad hace 2 meses»)"):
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

# --- Informe: descarga y envío por correo ---------------------------------------------------
if st.session_state.last_answer:
    st.divider()
    st.markdown("#### 📄 Informe de tu consulta")
    st.caption("Incluye tus datos, el cuadro comparativo de caminos, la vía elegida con requisitos y pasos, y las fuentes.")
    md_report = informe.build_report_md(
        st.session_state.user_profile,
        st.session_state.eligibility,
        st.session_state.last_answer["text"],
        st.session_state.last_answer["sources"],
        normativa.hoy(),
    )
    html_report = informe.to_html(md_report)
    nombre = f"informe_legalmigra_{normativa.hoy():%Y%m%d}"
    c1, c2 = st.columns(2)
    c1.download_button("Descargar informe (HTML, para imprimir o guardar en PDF)", html_report,
                       file_name=f"{nombre}.html", mime="text/html", use_container_width=True)
    c2.download_button("Descargar informe (Markdown)", md_report,
                       file_name=f"{nombre}.md", mime="text/markdown", use_container_width=True)

    with st.expander("✉️ Recibir el informe por correo"):
        if not mailer.configurado():
            st.caption("El envío por correo no está configurado en este servidor (variables SMTP_*, ver README).")
        else:
            email = st.text_input("Tu correo electrónico")
            despacho = mailer.correo_despacho()
            copia = st.checkbox("Enviar también una copia al despacho de abogados colaborador") if despacho else False
            ok = st.checkbox("Acepto que el informe, con los datos que he dado, se envíe a los correos indicados.")
            if st.button("Enviar informe", disabled=not ok):
                destinos = ([email] if mailer.email_valido(email) else []) + ([despacho] if copia else [])
                if not destinos:
                    st.error("Escribe un correo válido.")
                else:
                    try:
                        mailer.enviar(
                            destinos,
                            "Tu informe de orientación - LegalMigra IA",
                            "Adjuntamos el informe generado por LegalMigra IA (asistente de inteligencia artificial). "
                            "Es orientativo y no sustituye el asesoramiento de un abogado/a.",
                            [(f"{nombre}.html", html_report, "html")],
                        )
                        st.success("Informe enviado.")
                    except Exception as e:
                        st.error(f"No se pudo enviar el correo: {e}")

    with st.expander("Ver informe"):
        st.markdown(md_report)
