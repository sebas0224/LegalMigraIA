# ⚖️ LegalMigraIA

**Asistente virtual inteligente para orientación en trámites de extranjería y homologación de títulos universitarios en España**  
**Intelligent virtual assistant for guidance on Spanish immigration procedures**

> 🚧 **MVP en desarrollo activo** — Este proyecto se encuentra en fase MVP (Producto Mínimo Viable) y está siendo mejorado de forma continua en términos de precisión, rendimiento y experiencia de usuario.  
> 🚧 **Actively developed MVP** — This project is in MVP (Minimum Viable Product) stage and is being continuously improved in terms of accuracy, performance, and user experience.

---

## 🇪🇸 Español

### 📌 ¿Qué es LegalMigraIA?

LegalMigraIA es un asistente basado en **RAG (Retrieval-Augmented Generation)** que guía a personas extranjeras a través de los trámites de extranjería en España y del reconocimiento de sus títulos universitarios (homologación, declaración de equivalencia y convalidación).

El sistema conduce al usuario por un **flujo de decisión inteligente**: realiza preguntas de filtro para entender su situación, identifica las opciones legales que aplican a su caso y le explica los pasos concretos a seguir según la normativa oficial del BOE.

> 💬 **Versión actual:** La interacción es completamente por **chat de texto**. La modalidad de voz (conversacional por audio) está prevista en próximas versiones.

---

### 🔄 ¿Cómo funciona?

```
Usuario inicia conversación
        ↓
Se detecta el trámite: extranjería u homologación de títulos
        ↓
El asistente realiza preguntas de filtro
(nacionalidad, situación actual, tipo de trámite...)
        ↓
El sistema identifica las opciones legales aplicables
        ↓
Presenta las opciones al usuario y le pide que elija
        ↓
Responde con los pasos concretos según la Ley de Extranjería
```

---

### 🛠️ Stack tecnológico

| Componente | Tecnología |
|---|---|
| LLM | `gpt-oss:20b` vía Ollama (modelo local) |
| Framework RAG | LangChain + LangGraph |
| Base vectorial | ChromaDB |
| Embeddings | HuggingFace Embeddings |
| Fuentes legales | RD 1155/2024 (Reglamento de Extranjería), RD 1074/2026 y RD 889/2022 (homologación) — ver `sources.json` |
| Interfaz | Streamlit |
| Containerización | Docker |

---

### 💡 Casos de uso

- Personas recién llegadas a España que no saben qué trámite les corresponde
- Orientación sobre renovaciones, autorizaciones de residencia y trabajo
- Consultas sobre reagrupación familiar, estudiantes, arraigo, etc.
- Homologación de títulos a profesiones reguladas, equivalencia a Grado/Máster/Doctorado y convalidación de estudios parciales
- Guía paso a paso basada en la normativa vigente

---

### 🗺️ Roadmap — Mejoras previstas

- [ ] Interfaz de voz (input/output por audio)
- [ ] Soporte multiidioma (inglés, francés, árabe)
- [ ] Despliegue en la nube (Azure / Hugging Face Spaces)
- [x] Varias normas con metadatos de vigencia (`sources.json`)
- [x] Flujo de homologación de títulos (RD 1074/2026, en vigor el 17/01/2027)
- [ ] Actualización automática de la base legal con nuevas publicaciones del BOE (API de datos abiertos del BOE)
- [ ] Conjunto de preguntas de evaluación con respuestas esperadas
- [ ] Mejora del grafo de decisión para casos más complejos

---

### 🚀 Instalación y ejecución

**Requisitos previos**
- Python 3.11+
- [Ollama](https://ollama.com/download) instalado y corriendo
- Modelo descargado: `ollama pull gpt-oss:20b`

```bash
# 1. Clonar el repositorio
git clone https://github.com/sebas0224/LegalMigraIA.git
cd LegalMigraIA

# 2. Crear y activar entorno virtual
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Descargar los PDF del BOE y vectorizarlos
python download_boe.py
python ingest.py --reset      # --reset la primera vez o tras cambiar el parser

# 5. Lanzar la aplicación
streamlit run app.py
```

La app se abre en `http://localhost:8501`

---

Para probar cómo respondería en otra fecha (p. ej. tras la entrada en vigor del RD 1074/2026):

```bash
set LEGALMIGRA_FECHA=2027-02-01      # Windows (cmd)
# export LEGALMIGRA_FECHA=2027-02-01 # Mac/Linux
streamlit run app.py
```

### 🐳 Docker

```bash
docker compose up -d
docker compose exec ollama ollama pull gpt-oss:20b
docker compose exec backend python download_boe.py
docker compose exec backend python ingest.py --reset
```

---

### 📄 Fuentes legales

Las normas se declaran en `sources.json` (id, PDF, ámbito y fechas de vigencia). Para añadir una nueva, basta con añadir una entrada y ejecutar `python download_boe.py && python ingest.py --only <ID>`.

| Norma | BOE | Ámbito | Vigencia |
|---|---|---|---|
| RD 1155/2024, Reglamento de la LO 4/2000 (extranjería) | BOE-A-2024-24099 | extranjería | desde 20/05/2025 |
| RD 889/2022, homologación y equivalencia de títulos | BOE-A-2022-17045 | homologación | hasta 16/01/2027 (derogado) |
| RD 1074/2026, reconocimiento de títulos universitarios extranjeros | BOE-A-2026-25029 | homologación | desde 17/01/2027 |

**Homologación y periodo transitorio.** `normativa.py` calcula, sin depender del LLM, qué norma se aplica según la fecha y si la persona ya tenía una solicitud presentada: hasta el 16/01/2027 rige el RD 889/2022; desde el 17/01/2027 el RD 1074/2026, y quien tuviera un expediente en curso puede acogerse al nuevo procedimiento en los 30 días naturales siguientes.

> ⚠️ LegalMigraIA ofrece orientación informativa y no sustituye el asesoramiento jurídico profesional.

---

## 🇬🇧 English

### 📌 What is LegalMigraIA?

LegalMigraIA is a **RAG (Retrieval-Augmented Generation)**-based assistant that guides foreign nationals through immigration procedures in Spain.

The system leads users through an **intelligent decision flow**: it asks filtering questions to understand their situation, identifies the legal options that apply to their case, and explains the specific steps to follow according to the official BOE regulations.

> 💬 **Current version:** Interaction is entirely via **text chat**. Voice mode (audio-based conversation) is planned for future releases.

---

### 🔄 How does it work?

```
User starts conversation
        ↓
Assistant asks filtering questions
(nationality, current status, type of procedure...)
        ↓
System identifies applicable legal options
        ↓
Presents options to the user and asks them to choose
        ↓
Responds with concrete steps according to Immigration Law
```

---

### 🛠️ Tech stack

| Component | Technology |
|---|---|
| LLM | `gpt-oss:20b` via Ollama (local model) |
| RAG Framework | LangChain + LangGraph |
| Vector database | ChromaDB |
| Embeddings | HuggingFace Embeddings |
| Legal sources | RD 1155/2024 (Immigration Regulation), RD 1074/2026 and RD 889/2022 (degree recognition) — see `sources.json` |
| Interface | Streamlit |
| Containerization | Docker |

---

### 💡 Use cases

- Newcomers to Spain who don't know which procedure applies to them
- Guidance on renewals, residence and work authorizations
- Queries about family reunification, students, arraigo (social roots), etc.
- Step-by-step guidance based on current regulations

---

### 🗺️ Roadmap — Planned improvements

- [ ] Voice interface (audio input/output)
- [ ] Multi-language support (English, French, Arabic)
- [ ] Cloud deployment (Azure / Hugging Face Spaces)
- [ ] Automatic legal database updates with new BOE publications
- [ ] Improved decision graph for more complex cases

---

### 🚀 Installation & usage

**Prerequisites**
- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running
- Model downloaded: `ollama pull gpt-oss:20b`

```bash
# 1. Clone the repository
git clone https://github.com/sebas0224/LegalMigraIA.git
cd LegalMigraIA

# 2. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the BOE PDFs and vectorize them
python download_boe.py
python ingest.py --reset

# 5. Launch the app
streamlit run app.py
```

App opens at `http://localhost:8501`

---

### 📄 Legal source

Sources are declared in `sources.json`: the Immigration Regulation (RD 1155/2024, BOE-A-2024-24099) and the rules on recognition of foreign university degrees (RD 889/2022 until 16 Jan 2027, RD 1074/2026 from 17 Jan 2027). `normativa.py` picks the applicable rule by date.

---

## 👤 Autor / Author

**Juan Sebastián Gámez Caviedes**  
Data Engineer @ NTT DATA | RAG & Generative AI Systems  
📧 jsgc0206@gmail.com  
🔗 [github.com/sebas0224](https://github.com/sebas0224)

---

> *Proyecto desarrollado como parte de la especialización en sistemas RAG y bases vectoriales aplicados a dominios legales.*  
> *Project developed as part of a specialization in RAG systems and vector databases applied to legal domains.*
