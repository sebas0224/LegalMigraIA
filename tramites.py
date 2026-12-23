"""Configuración de los trámites: preguntas de perfil, detección del ámbito, catálogo de vías
(cases.json) y artículos que el RAG debe recuperar para cada vía.

Los artículos son solo "punteros" al texto del BOE indexado: el contenido (plazos,
requisitos...) siempre sale de los fragmentos recuperados, nunca de este archivo.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import normativa

CASES_PATH = os.getenv("CASES_PATH", "./cases.json")

RD_EXTRANJERIA = "RD_1155_2024"
RD_NACIONALIDAD = "RD_1004_2015"
ORDEN_NACIONALIDAD = "ORDEN_JUS_1625_2016"
CODIGO_CIVIL = "CODIGO_CIVIL"

AMBITOS = {
    "extranjeria": "Extranjería",
    "homologacion": "Homologación de títulos universitarios",
    "nacionalidad": "Nacionalidad española",
}

# ---------------------------------------------------------------------------
# Preguntas de perfil (máximo 10 por ámbito). No se preguntan datos penales ni de salud:
# si un trámite los exige como documento, aparecen como requisito en el checklist.
# ---------------------------------------------------------------------------
ONBOARDING_QUESTIONS: Dict[str, Dict[str, str]] = {
    "extranjeria": {
        "situacion_geografica": "¿Actualmente te encuentras en España o fuera de España?",
        "tiempo_residencia": "¿Cuánto tiempo llevas viviendo en España? (Ej: 2 años, 6 meses; o 'no vivo en España')",
        "tipo_autorizacion": "¿Qué autorización de residencia o estancia tienes ahora y cuándo caduca? (Ej: estudiante, no lucrativa, reagrupación familiar, cuenta ajena, cuenta propia, arraigo, larga duración… o 'ninguna')",
        "asilo_pendiente": "¿Tienes una solicitud de protección internacional (asilo) en trámite o concedida? (Sí/No)",
        "vinculos_familiares": "¿Tienes cónyuge, pareja registrada, hijos o padres que sean españoles o residentes legales en España? ¿Quiénes?",
        "estudios": "¿Estudias o quieres estudiar en España? (Ej: grado o máster universitario, FP, certificado de profesionalidad, curso de idiomas… o 'no')",
        "oferta_empleo": "¿Tienes una oferta o contrato de trabajo en España? Si es así, ¿qué puesto y cuántas horas a la semana?",
        "cualificacion_profesional": "¿Tienes la titulación o experiencia que exige ese puesto (o el trabajo que buscas)? Cuéntanos brevemente.",
        "solvencia_economica": "¿Cuentas con medios económicos para vivir en España (ahorros, ingresos, beca o familiares que te mantengan)?",
        "documentacion_viaje": "¿Tienes pasaporte en vigor? (Sí/No, y fecha de caducidad si la sabes)",
    },
    "homologacion": {
        "hom_titulo": "¿Qué título universitario tienes (Grado/licenciatura, Máster o Doctorado), de qué carrera y en qué país lo obtuviste? ¿Lo terminaste o son estudios parciales?",
        "hom_objetivo": "¿Para qué lo necesitas? (a) ejercer una profesión regulada en España (médico, enfermería, ingeniería, maestro, abogacía…), (b) que se reconozca tu nivel académico (oposiciones, empleo, doctorado…), o (c) continuar los estudios en una universidad española.",
        "hom_idioma": "¿Tu país tiene el español como lengua oficial? Si no, ¿tienes un certificado de español B2 o superior (DELE, SIELE…)?",
        "hom_residencia": "¿Vives en España? Si es así, ¿tienes nacionalidad española o de la UE, o un TIE vigente (¿hasta cuándo?), caducado o en renovación, o no tienes TIE? Si vives en otro país, escribe 'no vivo en España' y si tienes pasaporte o NIE vigente.",
        "hom_solicitud_previa": "¿Ya presentaste antes una solicitud de homologación o equivalencia de este título? Si es así, ¿en qué fecha?",
        "hom_preferente": "¿Estás en alguna de estas situaciones? Refugio o razones humanitarias, protección temporal, precontrato de trabajo altamente cualificado o de investigación, o admisión en un Máster oficial en España. (Indica cuál o escribe 'ninguna')",
    },
    "nacionalidad": {
        "nac_estado": "¿Ya presentaste la solicitud de nacionalidad? Si es así, ¿en qué fecha y qué estado aparece en la consulta del expediente? (o 'no la he presentado')",
        "nac_via": "¿Por qué vía la pides o la pediste? (residencia en España, matrimonio con español/a, nacido/a en España, hijo/a o nieto/a de español/a de origen, otra)",
        "nac_pais": "¿Cuál es tu nacionalidad actual?",
        "nac_tiempo": "¿Cuántos años llevas residiendo legalmente en España, y con qué tipo de autorización (el tiempo como estudiante cuenta de forma distinta)?",
        "nac_examenes": "¿Tienes aprobados el DELE A2 (o superior) y el examen CCSE del Instituto Cervantes, o crees que estás exento/a?",
    },
}

HOMOLOGACION_RE = re.compile(
    r"homolog|equivalen|convalid|t[ií]tulo universitario|naric|aneca|meces|"
    r"1074/2026|889/2022|reconocimiento (?:del|de mi) t[ií]tulo|profesi[oó]n regulada",
    re.IGNORECASE,
)
NACIONALIDAD_RE = re.compile(
    r"nacionalidad|nacionaliz|ciudadan[ií]a espa[nñ]ola|pasaporte espa[nñ]ol|\bccse\b|"
    r"jura de (?:la )?nacionalidad|1004/2015|hacerme espa[nñ]ol",
    re.IGNORECASE,
)


def detectar_ambito(texto: str) -> Optional[str]:
    """Ámbito que se deduce del texto, o None si no hay señales claras."""
    if HOMOLOGACION_RE.search(texto or ""):
        return "homologacion"
    if NACIONALIDAD_RE.search(texto or ""):
        return "nacionalidad"
    return None


def load_cases(ambito: Optional[str] = None) -> List[dict]:
    try:
        with open(CASES_PATH, "r", encoding="utf-8") as f:
            cases = json.load(f).get("cases", [])
    except Exception:
        return []
    if ambito:
        cases = [c for c in cases if c.get("ambito", "extranjeria") == ambito]
    return cases


def match_case(text: str, cases: List[dict]) -> Optional[str]:
    """Caso cuyas señales aparecen más veces en el texto (None si ninguna)."""
    t = (text or "").lower()
    best, best_hits = None, 0
    for c in cases:
        terms = [x.lower() for x in c.get("signals", [])] + c["id"].split("_")
        hits = sum(1 for term in terms if len(term) > 2 and term in t)
        if hits > best_hits:
            best, best_hits = c["id"], hits
    return best


# ---------------------------------------------------------------------------
# Artículos clave por vía
# ---------------------------------------------------------------------------
# Renovación: depende del tipo de autorización (RD 1155/2024). Gana la primera coincidencia.
RENOVACION_ARTICULOS = [
    (("larga duración-ue", "larga duracion-ue", "larga duración ue", "ue de larga"), ["Artículo 178", "Artículo 209"]),
    (("larga duración", "larga duracion", "permanente"), ["Artículo 185", "Artículo 209"]),
    (("estudi", "estancia"), ["Artículo 55", "Artículo 209"]),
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


# Artículos que enumeran los documentos de la solicitud: se recuperan siempre enteros, porque
# un requisito que quede en el último fragmento (p. ej. el nivel B2) no puede perderse.
ARTICULOS_DOCUMENTACION = {
    (normativa.RD_NUEVO, "Artículo 11"),
    (normativa.RD_ANTERIOR, "Artículo 13"),
    (ORDEN_NACIONALIDAD, "Anexo"),
}


def _fuera_de_espana(profile: Dict) -> bool:
    t = (profile.get("situacion_geografica") or "").lower()
    return "fuera" in t or t.startswith("no")


def _ya_presentada(profile: Dict) -> bool:
    t = (profile.get("nac_estado") or "").strip().lower()
    return bool(t) and not (t.startswith("no") or "no la he" in t)


def claves_para(case_id: str, profile: Dict) -> List[Tuple[str, str]]:
    """Pares (norma_id, artículo) que se recuperan siempre para la vía elegida."""
    ambito = profile.get("ambito", "extranjeria")

    if ambito == "homologacion":
        return normativa.articulos_clave(case_id, profile)

    if case_id == "renovacion_tie":
        return [(RD_EXTRANJERIA, a) for a in articulos_renovacion(profile.get("tipo_autorizacion", ""))]

    if case_id == "estancia_estudios":
        if _fuera_de_espana(profile):  # visado desde el consulado
            arts = ["Artículo 34", "Artículo 35", "Artículo 36", "Artículo 55", "Artículo 57"]
        else:  # autorización solicitada estando en España
            arts = ["Artículo 52", "Artículo 53", "Artículo 54", "Artículo 55", "Artículo 57", "Artículo 190"]
        return [(RD_EXTRANJERIA, a) for a in arts]

    if case_id == "nacionalidad_residencia":
        return (
            [(CODIGO_CIVIL, a) for a in ("Artículo 21", "Artículo 22")]
            + [(RD_NACIONALIDAD, a) for a in ("Artículo 4", "Artículo 5", "Artículo 6", "Artículo 11")]
            + [(ORDEN_NACIONALIDAD, a) for a in ("Artículo 10", "Anexo")]
        )

    if case_id == "seguimiento_nacionalidad":
        return (
            [(RD_NACIONALIDAD, a) for a in ("Artículo 10", "Artículo 11", "Artículo 12", "Artículo 14")]
            + [(ORDEN_NACIONALIDAD, a) for a in ("Artículo 2", "Artículo 7", "Artículo 11", "Artículo 13")]
        )

    return []


def vias_sugeridas_por_perfil(ambito: str, profile: Dict) -> Optional[str]:
    """Regla simple para nacionalidad: si ya la presentó, la vía es el seguimiento."""
    if ambito == "nacionalidad":
        return "seguimiento_nacionalidad" if _ya_presentada(profile) else "nacionalidad_residencia"
    return None
