# ⚖️ LegalMigraIA

**Asistente de IA para orientación en trámites de extranjería, homologación de títulos universitarios y nacionalidad en España**  
**AI assistant for guidance on Spanish immigration, foreign degree recognition and citizenship procedures**

> 🚧 **MVP en desarrollo activo.** Las respuestas son orientativas y las genera un sistema de IA: no sustituyen el asesoramiento de un abogado/a.

![tests](https://github.com/sebas0224/LegalMigraIA/actions/workflows/tests.yml/badge.svg)

---

## 🇪🇸 Español

### 📌 ¿Qué es LegalMigraIA?

Un asistente **RAG (Retrieval-Augmented Generation)** que guía a personas extranjeras en sus trámites en España. Hace unas pocas preguntas sobre su situación, **compara todas las vías posibles en un cuadro**, recomienda la mejor y explica requisitos, pasos y plazos **citando el artículo del BOE** de donde sale cada dato. Al final genera un **informe** descargable o enviable por correo (a la persona y, si lo autoriza, al despacho).

| Ámbito | Vías | Normas |
|---|---|---|
| Extranjería | Arraigo social, arraigo socioformativo, cuenta ajena, renovación de autorización/TIE, estancia por estudios | RD 1155/2024 |
| Homologación de títulos | Homologación a profesión regulada, equivalencia académica, convalidación de estudios | RD 1074/2026 (desde 17/01/2027) y RD 889/2022 (hasta 16/01/2027) |
| Nacionalidad | Solicitud por residencia, seguimiento de una solicitud ya presentada | Código Civil (arts. 17-28), RD 1004/2015, Orden JUS/1625/2016 |

### 🔄 Cómo funciona

```
Consulta inicial → se detecta el ámbito (extranjería / homologación / nacionalidad)
      ↓
Hasta 10 preguntas de perfil (no se piden datos penales ni de salud)
      ↓
Cuadro comparativo de TODAS las vías + detalle + ⭐ mejor opción y por qué
      ↓
La persona elige vía → el RAG recupera los artículos que la regulan (tramites.py)
      ↓
Respuesta: Resumen · Requisitos (✅ ⬜ ❓) · Pasos · Datos que faltan · Fuentes
      ↓
Informe HTML/Markdown descargable o por correo
```

**Principio de diseño:** los datos legales (plazos, requisitos, porcentajes) salen siempre del texto del BOE indexado. El código solo contiene lógica: qué norma rige según la fecha (`normativa.py`), qué artículos regulan cada vía (`tramites.py`) y cálculos de fechas.

### 🗂️ Estructura

| Archivo | Qué hace |
|---|---|
| `app.py` | Interfaz Streamlit: aviso de IA, consentimiento, chat, informe y envío por correo |
| `graph_es.py` | Flujo LangGraph: ámbito → perfil → comparativa → recuperación → respuesta → verificación |
| `tramites.py` | Preguntas de perfil, detección del ámbito y artículos clave por vía |
| `normativa.py` | Norma aplicable según la fecha (periodo transitorio de homologación) |
| `llm.py` | Proveedor del modelo: Ollama local o API compatible con OpenAI |
| `ingest.py` / `download_boe.py` | Descarga de los PDF del BOE e indexación en Chroma con metadatos |
| `boe_monitor.py` | Vigilancia diaria del BOE con su API de datos abiertos |
| `informe.py` / `mailer.py` | Informe (Markdown/HTML) y envío por SMTP |
| `sources.json` / `cases.json` | Catálogo de normas y de vías |
| `eval/` | Batería de evaluación con el modelo real |
| `tests/` | Tests automáticos (sin PDFs ni modelos) |
| `PRIVACIDAD.md` | Plantilla de política de privacidad (**revisar con un profesional**) |

### 🚀 Instalación (local, Windows)

```powershell
git clone https://github.com/sebas0224/LegalMigraIA.git
cd LegalMigraIA
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # y edita lo que necesites
python download_boe.py           # descarga los PDF del BOE
python ingest.py --reset         # crea la base vectorial
streamlit run app.py
```

Con Ollama instalado y el modelo descargado (`ollama pull gpt-oss:20b`). Para simular otra fecha: `$env:LEGALMIGRA_FECHA="2027-02-01"` antes de `streamlit run app.py`.

La app, el monitor y el evaluador cargan `.env` automáticamente.

### 🤖 Modelo por API (cuando haya clientes)

```
LLM_PROVIDER=openai
LLM_API_BASE=https://api.<proveedor>/v1
LLM_API_KEY=...
LLM_MODEL=<modelo>
```

Sirve cualquier API compatible con OpenAI. Para datos personales conviene un proveedor con servidores en la UE y contrato de encargado del tratamiento. Antes de elegir, compara calidad y coste con `python eval/evaluar.py`.

### ✉️ Informe por correo

Rellena las variables `SMTP_*` en `.env` (con Gmail hace falta una «contraseña de aplicación»). `LAWYER_EMAIL` añade la opción de enviar copia al despacho colaborador. Sin `SMTP_*`, la app solo ofrece la descarga.

### 📰 Vigilancia diaria del BOE

`boe_monitor.py` usa la **API oficial de datos abiertos del BOE** (no hace scraping):
1. Si una norma de `sources.json` tiene nueva versión consolidada, la descarga y la reindexa sola. Si aparece derogada, avisa.
2. Revisa el sumario del día y lista las disposiciones nuevas que coinciden con palabras clave (extranjería, nacionalidad, homologación…) para que **una persona decida** si se incorporan.

El resultado se acumula en `novedades_boe.md` y, con `MONITOR_EMAIL`, llega por correo.

Programarlo cada día a las 7:00 en Windows (desde la carpeta del proyecto):

```powershell
schtasks /Create /SC DAILY /ST 07:00 /TN "LegalMigraIA BOE" /TR "cmd /c cd /d $PWD && .venv\Scripts\python.exe boe_monitor.py --dias 2 >> monitor.log 2>&1"
```

En Docker lo hace el servicio `monitor`.

### 🧪 Calidad

```powershell
pip install -r requirements-dev.txt
pytest -q                      # tests automáticos (también en GitHub Actions)
python eval/evaluar.py         # batería con el modelo real → eval_resultados/
```

La batería (`eval/eval_set.json`) mide si el RAG recupera el artículo correcto, si la respuesta lo cita y si menciona los datos clave. Las respuestas esperadas están comprobadas contra el texto del BOE, pero **deben validarlas un abogado/a** (`validado_abogado`).

### 🐳 Docker

```bash
cp .env.example .env
docker compose up -d     # Ollama + descarga del modelo + app (descarga el BOE e indexa la 1ª vez) + monitor
```

App en http://localhost:8501. Con GPU NVIDIA, descomenta el bloque `deploy` del servicio `ollama`.

### 🌐 Versión web gratuita (Render + Supabase + Cloudflare)

La misma app, sin PyTorch ni Ollama, para enseñarla a despachos:

| Pieza | Servicio | Variables |
|---|---|---|
| App Streamlit | Render, plan gratis, Frankfurt (`render.yaml`) | — |
| Base vectorial | Supabase (Postgres + pgvector), región UE | `VECTOR_BACKEND=supabase`, `DATABASE_URL` |
| Embeddings | Cloudflare Workers AI, `bge-m3` | `EMBEDDINGS_PROVIDER=cloudflare`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |
| Modelo de lenguaje | Cloudflare Workers AI, `gpt-oss-20b` | `LLM_PROVIDER=openai`, `LLM_API_KEY`, `LLM_MODEL` |

1. Pon esas variables en `.env` (ver `.env.example`) y comprueba las claves con `python comprobar_servicios.py`.
2. La ingesta se hace **desde tu ordenador** (tiene los PDF) hacia Supabase: `python ingest.py --reset`.
3. En Render: *New > Blueprint* con este repositorio y rellena las claves que pide.
4. La vigilancia del BOE sigue en tu ordenador: con el mismo `.env`, reindexa directamente en Supabase.

En el plan gratis, Render apaga la app tras 15 min sin visitas (tarda ~1 min en volver), Supabase pausa el
proyecto tras 7 días sin uso y Cloudflare permite 10.000 «neuronas» de IA al día. También se puede usar Groq
y Mistral, pero el plan gratis de Groq (8.000 tokens por minuto) es menor que una consulta de esta app y la
API de Mistral es de pago.

### ⚖️ Cumplimiento

- **Aviso de IA (art. 50 del Reglamento europeo de IA):** visible antes de empezar y en cada respuesta.
- **RGPD:** consentimiento antes de empezar, minimización (sin datos penales ni de salud), sin cuentas ni historiales (todo vive en la sesión), envío por correo solo con autorización expresa. `PRIVACIDAD.md` es una plantilla que hay que completar y revisar.

### 🗺️ Roadmap

- [x] Varias normas con vigencia y selección por fecha
- [x] Homologación (RD 1074/2026), nacionalidad y estancia por estudios
- [x] Cuadro comparativo de vías e informe por correo
- [x] Vigilancia diaria del BOE, tests y batería de evaluación
- [ ] Validación jurídica de la batería por un profesional colegiado
- [x] Versión web gratuita (Render + Supabase + Cloudflare)
- [ ] Backend FastAPI + widget para webs de despachos y base vectorial gestionada (según demanda)
- [ ] Más idiomas y panel para despachos

---

## 🇬🇧 English (summary)

RAG assistant that guides foreign nationals through Spanish immigration, foreign degree recognition and citizenship procedures. It asks up to 10 profile questions, compares all possible routes in a table, recommends the best one and explains requirements, steps and deadlines citing the exact BOE article. Legal facts always come from the indexed BOE texts; code only holds logic (which rule applies on which date, which articles govern each route). Includes a downloadable/e-mailable report, daily BOE monitoring through the official open-data API, automated tests (GitHub Actions) and an evaluation set. Run it with the commands above or `docker compose up -d`.

---

## 👤 Autor / Author

**Juan Sebastián Gámez Caviedes**  
Data Engineer @ NTT DATA | RAG & Generative AI Systems  
📧 jsgc0206@gmail.com  
🔗 [github.com/sebas0224](https://github.com/sebas0224)

---

> *Proyecto desarrollado como parte de la especialización en sistemas RAG y bases vectoriales aplicados a dominios legales.*  
> *Project developed as part of a specialization in RAG systems and vector databases applied to legal domains.*
