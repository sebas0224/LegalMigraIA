import streamlit as st
import time
import os
from graph_es import build_graph as build_graph_es

# Read model name from environment (same convention used in graph_es.py)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")

st.set_page_config(
    page_title="LegalMigra IA",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


with st.sidebar:
    st.image("https://www.ollama.com/public/ollama.png", width=100)
    st.title("Configuración")
    
    st.divider()
    
    st.markdown("### Información del Sistema")
    st.info(f"""
    **Modelo:** {OLLAMA_MODEL} (Ollama local)
    **Dataset:** Decreto BOE-A-2024-24099
    **Embeddings:** Multilingual E5 Large
    """)
    
    fast_mode = st.checkbox("🚀 Modo Rápido", value=True, help="Salta las verificaciones de alucinaciones para mayor velocidad.")
    
    if st.button("Limpiar Conversación"):
        st.session_state.messages = []
        st.session_state.user_profile = {}
        st.session_state.current_onboarding_key = None
        st.session_state.waiting_for_query = False
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "user_profile" not in st.session_state:
    st.session_state.user_profile = {}

if "current_onboarding_key" not in st.session_state:
    st.session_state.current_onboarding_key = None

if "waiting_for_query" not in st.session_state:
    st.session_state.waiting_for_query = False

if "graph" not in st.session_state:
    with st.spinner("Inicializando motor de conocimiento..."):
        st.session_state.graph = build_graph_es()

st.title("⚖️ LegalMigra IA")
st.markdown("##### Asistente inteligente especializado en el Decreto BOE-A-2024-24099")


with st.sidebar:
    st.divider()
    st.markdown("### Perfil del Usuario")
    if not st.session_state.user_profile:
        st.write("No hay información recolectada aún.")
    else:
        for k, v in st.session_state.user_profile.items():
            st.write(f"**{k.replace('_', ' ').capitalize()}:** {v}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            st.markdown("---")
            cols = st.columns(len(message["sources"]))
            for i, source in enumerate(message["sources"]):
                st.markdown(f'<span class="source-tag">{source}</span>', unsafe_allow_html=True)

if prompt := st.chat_input("¿En qué puedo ayudarte hoy?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

   
    actual_question = prompt
    if st.session_state.current_onboarding_key:
        if st.session_state.current_onboarding_key == "final_query":
            actual_question = prompt
            st.session_state.waiting_for_query = False
        else:
            st.session_state.user_profile[st.session_state.current_onboarding_key] = prompt
         
            actual_question = "" 
        st.session_state.current_onboarding_key = None

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        with st.status("Procesando consulta...", expanded=True) as status:
            inputs = {
                "question": actual_question, 
                "fast_mode": fast_mode,
                "user_profile": st.session_state.user_profile,
                "waiting_for_query": st.session_state.waiting_for_query
            }
            try:
                result = None
                for step in st.session_state.graph.stream(inputs, stream_mode="updates"):
                    for node_name, output in step.items():
                        if node_name == "onboarding":
                            if output.get("next_question"):
                                st.write("📝 Solicitando información adicional...")
                            else:
                                st.write("✅ Información de perfil completa.")
                        elif node_name == "retrieve":
                            st.write("🔍 Recuperando fragmentos legales...")
                        elif node_name == "grade_documents":
                            if fast_mode:
                                st.write("⏩ Saltando filtrado de documentos (Modo Rápido)")
                            else:
                                st.write("⚖️ Evaluando relevancia de los documentos...")
                        elif node_name == "generate":
                            st.write("✍️ Generando respuesta...")
                        elif node_name == "check_hallucinations":
                            if fast_mode:
                                st.write("⏩ Saltando verificación de alucinaciones (Modo Rápido)")
                            else:
                                st.write("🕵️ Verificando precisión y utilidad...")
                        
                        # Store the last output
                        result = output

                status.update(label="✅ Procesado", state="complete", expanded=False)
                
            except Exception as e:
                st.error(f"Error al procesar la consulta: {e}")
                st.session_state.messages.append({"role": "assistant", "content": f"Lo siento, ocurrió un error: {e}"})


        if result:
            next_q = result.get("next_question")
            if next_q:
                full_response = next_q
                st.session_state.current_onboarding_key = result.get("next_key")
                st.session_state.waiting_for_query = result.get("waiting_for_query", False)
            else:
                full_response = result.get("generation", "No se pudo generar una respuesta.")
            
            sources = []
            if 'documents' in result and result['documents']:
                seen = set()
                for doc in result['documents']:
                    art = doc.metadata.get('articulo', 'Unknown')
                    if art not in seen:
                        sources.append(art)
                        seen.add(art)
            
            message_placeholder.markdown(full_response)
            
            if sources:
                st.markdown("---")
                st.markdown(" **Fuentes consultadas:**")
                source_html = " ".join([f'<span class="source-tag">{s}</span>' for s in sources])
                st.markdown(source_html, unsafe_allow_html=True)
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": sources
            })