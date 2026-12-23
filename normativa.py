"""Lógica temporal de la homologación de títulos universitarios extranjeros.

Aquí solo hay cálculo de fechas (qué norma rige cada solicitud) y el mapa de artículos que el
RAG debe recuperar para cada vía. El contenido (plazos, requisitos, profesiones) lo aporta
siempre el texto del BOE indexado en Chroma.

Fuentes: RD 1074/2026, de 26 de noviembre (BOE-A-2026-25029, BOE 28/11/2026) y
RD 889/2022, de 18 de octubre (BOE-A-2022-17045), que queda derogado.
"""

import os
from datetime import date
from typing import Dict, List, Optional, Tuple

RD_NUEVO = "RD_1074_2026"
RD_ANTERIOR = "RD_889_2022"
ENTRADA_VIGOR_RD_NUEVO = date(2027, 1, 17)
DIAS_OPCION_TRANSITORIA = 30  # días naturales desde la entrada en vigor (disposición transitoria única)

def hoy() -> date:
    """Fecha de referencia. Se puede fijar con LEGALMIGRA_FECHA=AAAA-MM-DD para pruebas."""
    forced = os.getenv("LEGALMIGRA_FECHA")
    return date.fromisoformat(forced) if forced else date.today()


def tiene_solicitud_previa(profile: Dict) -> Optional[bool]:
    """Interpreta la respuesta libre a 'hom_solicitud_previa'. None = no contestada."""
    ans = (profile.get("hom_solicitud_previa") or "").strip().lower()
    if not ans:
        return None
    return not (ans.startswith("no") or ans in {"n", "ninguna", "nunca"})


def normas_para_busqueda(ambito: str, profile: Dict, fecha: Optional[date] = None) -> Optional[List[str]]:
    """IDs de norma (sources.json) que el retriever debe usar. None = sin filtro por norma."""
    if ambito != "homologacion":
        return None
    fecha = fecha or hoy()
    if fecha < ENTRADA_VIGOR_RD_NUEVO:
        # Periodo de transición: la norma vigente es la anterior, pero la nueva ya está publicada.
        return [RD_ANTERIOR, RD_NUEVO]
    if tiene_solicitud_previa(profile):
        return [RD_NUEVO, RD_ANTERIOR]
    return [RD_NUEVO]


def contexto_temporal(profile: Dict, fecha: Optional[date] = None) -> str:
    """Texto con la norma aplicable al caso concreto, calculado sin LLM."""
    fecha = fecha or hoy()
    previa = tiene_solicitud_previa(profile)
    fin_opcion = ENTRADA_VIGOR_RD_NUEVO.toordinal() + DIAS_OPCION_TRANSITORIA - 1
    fin_opcion = date.fromordinal(fin_opcion)

    if fecha < ENTRADA_VIGOR_RD_NUEVO:
        faltan = (ENTRADA_VIGOR_RD_NUEVO - fecha).days
        txt = (
            f"Hoy es {fecha:%d/%m/%Y}. Las solicitudes que se presenten HOY se rigen por el RD 889/2022. "
            f"El RD 1074/2026 ya está publicado (BOE 28/11/2026) y entra en vigor el 17/01/2027 "
            f"(dentro de {faltan} días); desde esa fecha deroga el RD 889/2022 y se aplica a las solicitudes nuevas. "
            "Quien haya presentado su solicitud antes podrá optar por pasarse al nuevo procedimiento "
            f"durante los {DIAS_OPCION_TRANSITORIA} días naturales siguientes a la entrada en vigor, "
            "por el canal que habilite el Ministerio en su web; si no lo hace, su expediente sigue tramitándose con normalidad."
        )
    else:
        txt = (
            f"Hoy es {fecha:%d/%m/%Y}. Está en vigor el RD 1074/2026 (desde el 17/01/2027), que derogó el RD 889/2022. "
            "Las solicitudes nuevas se rigen por el RD 1074/2026."
        )
        if previa:
            if fecha <= fin_opcion:
                txt += (
                    " El usuario indica que ya tenía una solicitud presentada: su expediente sigue con el régimen anterior "
                    f"salvo que opte por el nuevo procedimiento, para lo que tiene de plazo {DIAS_OPCION_TRANSITORIA} días "
                    f"naturales desde el 17/01/2027 (aprox. hasta el {fin_opcion:%d/%m/%Y}) en el canal de la web del Ministerio. "
                    "No debe presentar una solicitud nueva."
                )
            else:
                txt += (
                    " El usuario indica que ya tenía una solicitud presentada: el plazo para optar al nuevo procedimiento "
                    f"(30 días naturales desde el 17/01/2027) ya terminó, así que su expediente sigue con el régimen anterior."
                )
    return txt


# Artículos que regulan cada vía en cada norma. No son datos: son "punteros" para que el
# RAG recupere siempre el texto del BOE que toca (los números de artículo cambian entre normas).
ARTICULOS_CLAVE = {
    RD_NUEVO: {
        "homologacion_titulo": ["Artículo 5", "Artículo 11", "Artículo 12", "Artículo 13", "Artículo 14"],
        "equivalencia_titulo": ["Artículo 5", "Artículo 7", "Artículo 11", "Artículo 12", "Artículo 13"],
        "convalidacion_estudios": ["Artículo 20", "Artículo 21", "Artículo 22"],
        "_preferente": ["Disposición adicional segunda", "Disposición adicional tercera",
                        "Disposición adicional cuarta", "Disposición adicional quinta"],
        "_doctorado": ["Artículo 17", "Artículo 18"],
        "_transitoria": ["Disposición transitoria única"],
    },
    RD_ANTERIOR: {
        "homologacion_titulo": ["Artículo 9", "Artículo 11", "Artículo 13", "Artículo 18", "Artículo 19"],
        "equivalencia_titulo": ["Artículo 9", "Artículo 11", "Artículo 13", "Artículo 18"],
        "convalidacion_estudios": ["Artículo 22", "Artículo 23", "Artículo 24"],
        "_doctorado": ["Disposición adicional segunda"],
    },
}


def norma_principal(profile: Dict, fecha: Optional[date] = None) -> str:
    """Norma que rige la solicitud del usuario."""
    fecha = fecha or hoy()
    if fecha < ENTRADA_VIGOR_RD_NUEVO:
        return RD_ANTERIOR
    return RD_NUEVO


def articulos_clave(case_id: str, profile: Dict, fecha: Optional[date] = None) -> List[Tuple[str, str]]:
    """Pares (norma_id, artículo) que el retriever debe traer siempre para la vía elegida."""
    fecha = fecha or hoy()
    principal = norma_principal(profile, fecha)
    mapa = ARTICULOS_CLAVE[principal]
    # Primero lo específico del caso (si no, el límite de fragmentos lo deja fuera)
    pares: List[Tuple[str, str]] = []
    if fecha < ENTRADA_VIGOR_RD_NUEVO or tiene_solicitud_previa(profile):
        pares += [(RD_NUEVO, a) for a in ARTICULOS_CLAVE[RD_NUEVO]["_transitoria"]]
    if "doctor" in (profile.get("hom_titulo") or "").lower():
        pares += [(principal, a) for a in mapa.get("_doctorado", [])]
    pref = (profile.get("hom_preferente") or "").strip().lower()
    if principal == RD_NUEVO and pref and not pref.startswith(("ninguna", "no")):
        pares += [(principal, a) for a in mapa["_preferente"]]
    pares += [(principal, a) for a in mapa.get(case_id, [])]
    return pares


def contexto_identidad(profile: Dict, fecha: Optional[date] = None) -> str:
    """Documento de identidad que se exige según la fecha en que se presente la solicitud.

    Solo para homologación y equivalencia (RD 889/2022, art. 13.1; RD 1074/2026, art. 11.1).
    La convalidación de estudios parciales la tramita la universidad y no se rige por esos artículos.
    """
    if profile.get("chosen_path") == "convalidacion_estudios":
        return ""
    fecha = fecha or hoy()
    nueva = (
        "RD 1074/2026, Artículo 11: el documento de identidad debe ser válido y vigente. "
        "Español: DNI. Extranjero que NO reside en España: pasaporte o NIE. "
        "Extranjero que reside en España: obligatoriamente el TIE vigente "
        "(ciudadano de la UE: certificado de residencia). "
        "No hay que adjuntar la copia si autoriza la consulta de sus datos de identidad."
    )
    lineas = [
        "RESIDENCIA Y DOCUMENTO DE IDENTIDAD (solo homologación y equivalencia):",
        "- No es requisito residir en España para solicitarla.",
    ]
    if fecha < ENTRADA_VIGOR_RD_NUEVO:
        lineas += [
            "- Si presenta la solicitud antes del 17/01/2027: RD 889/2022, Artículo 13: documento que acredite su "
            "identidad y nacionalidad. Si reside en España, además autoriza la verificación de su identidad o, si no "
            "la autoriza, adjunta copia de un documento de identidad en vigor. Esta norma no menciona el TIE.",
            f"- Si la presenta desde el 17/01/2027: {nueva}",
        ]
    else:
        lineas.append(f"- {nueva}")
    lineas += [
        "- TIE caducado o en renovación: el RD 1074/2026 no aclara si se admite. No afirmes que sirve ni que no sirve: "
        "marca el requisito como pendiente y recomienda renovarlo, guardar el justificante de la renovación y "
        "confirmarlo con el Ministerio.",
        "- Reside en España sin TIE: la norma no aclara este caso. Recomienda consultarlo con el Ministerio o un abogado.",
        "- En la tabla de requisitos incluye una fila «Documento de identidad» según lo que el usuario respondió en "
        "'Hom residencia'. Si la fecha de caducidad del TIE es anterior a la de la solicitud, no está vigente.",
    ]
    return "\n".join(lineas)


def contexto_homologacion(profile: Dict, fecha: Optional[date] = None) -> str:
    partes = ["NORMA APLICABLE (calculada por fecha):\n" + contexto_temporal(profile, fecha),
              contexto_identidad(profile, fecha)]
    return "\n\n".join(p for p in partes if p)
