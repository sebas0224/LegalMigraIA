# Pasos para Ejecutar LegalMigra IA

# 🚀 Pasos para Ejecutar LegalMigra IA

LegalMigra IA utiliza:

- 🧠 **Modelo local vía Ollama (`gpt-oss:20b` — ChatGPT-OSS)**
- 🐍 **Backend Python local**
- 🌐 **Interfaz Streamlit**

Puedes ejecutarlo de dos formas:

- ✅ **Opción A — Ollama local (RECOMENDADO)**
- 🐳 **Opción B — Ollama con Docker**

---

# ✅ Opción A — Ejecutar con Ollama local (RECOMENDADO)

## 1️⃣ Verificar que Ollama está instalado y corriendo

##  Crear y activar el entorno virtual
# python3 -m venv .venv
# source .venv/bin/activate

##  instalar requirements 

# pip install -r requirements.txt 

## Ingestar el BOE (crear base vectorial)
# BOE-A-2024-24099-consolidado.pdf
# python ingest.py


## Ejecutar la aplicación web
# streamlit run app.py

# 1. activar entorno
source .venv/bin/activate

# 2. instalar dependencias
pip install -r requirements.txt

# 3. vectorizar BOE
python ingest.py

# 4. correr app
streamlit run app.py

## OPCION B

# Pasos para Ejecutar LegalMigra IA

Docker solo se usa para Ollama (el modelo LLM), y el código Python corre en tu máquina local.

1.  *Levantar Ollama con Docker:*
    ⁠ bash
    docker-compose up -d ollama
     ⁠

2.  *Instalar dependencias de Python :*
    ⁠ bash
    pip install -r requirements.txt
     ⁠

3.  *Ingestar los datos (crear la base de datos vectorial):*
    Esto procesa el PDF ⁠ BOE-A-2024-24099-consolidado.pdf ⁠.
    ⁠ bash
    python ingest.py
     ⁠

4.  *Ejecutar la aplicación Web:*
    ⁠ bash
    streamlit run app.py
