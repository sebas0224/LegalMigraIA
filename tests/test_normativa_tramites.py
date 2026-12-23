from datetime import date

import normativa
import tramites
from graph_es import contexto_fecha_solicitud, fecha_en_texto


def test_norma_segun_fecha():
    antes, despues = date(2026, 12, 12), date(2027, 3, 1)
    assert normativa.normas_para_busqueda("homologacion", {}, antes) == ["RD_889_2022", "RD_1074_2026"]
    assert normativa.normas_para_busqueda("homologacion", {"hom_solicitud_previa": "No"}, despues) == ["RD_1074_2026"]
    assert normativa.normas_para_busqueda("homologacion", {"hom_solicitud_previa": "Sí, en 2026"}, despues) == [
        "RD_1074_2026", "RD_889_2022"]
    assert normativa.normas_para_busqueda("extranjeria", {}, antes) is None


def test_plazo_transitorio_en_texto():
    txt = normativa.contexto_temporal({"hom_solicitud_previa": "Sí"}, date(2027, 1, 20))
    assert "30 días naturales" in txt and "15/02/2027" in txt


def test_articulos_clave_homologacion_priorizan_lo_especifico():
    pares = normativa.articulos_clave("homologacion_titulo", {"hom_preferente": "protección temporal"}, date(2027, 2, 1))
    assert pares[0] == ("RD_1074_2026", "Disposición adicional segunda")
    assert ("RD_1074_2026", "Artículo 14") in pares
    antes = normativa.articulos_clave("homologacion_titulo", {}, date(2026, 12, 12))
    assert antes[0] == ("RD_1074_2026", "Disposición transitoria única")
    assert ("RD_889_2022", "Artículo 18") in antes


def test_detectar_ambito():
    assert tramites.detectar_ambito("quiero homologar mi título") == "homologacion"
    assert tramites.detectar_ambito("presenté la nacionalidad hace 2 meses") == "nacionalidad"
    assert tramites.detectar_ambito("quiero renovar mi TIE") is None


def test_renovacion_segun_autorizacion():
    assert tramites.articulos_renovacion("trabajo por cuenta ajena") == ["Artículo 80", "Artículo 81", "Artículo 209"]
    assert tramites.articulos_renovacion("reagrupación familiar") == ["Artículo 71", "Artículo 209"]
    assert tramites.articulos_renovacion("larga duración") == ["Artículo 185", "Artículo 209"]
    assert tramites.articulos_renovacion("estudiante") == ["Artículo 55", "Artículo 209"]


def test_estudios_dentro_y_fuera():
    fuera = tramites.claves_para("estancia_estudios", {"situacion_geografica": "Fuera de España"})
    dentro = tramites.claves_para("estancia_estudios", {"situacion_geografica": "En España"})
    assert ("RD_1155_2024", "Artículo 34") in fuera and ("RD_1155_2024", "Artículo 52") not in fuera
    assert ("RD_1155_2024", "Artículo 52") in dentro and ("RD_1155_2024", "Artículo 190") in dentro


def test_via_nacionalidad_segun_estado():
    assert tramites.vias_sugeridas_por_perfil("nacionalidad", {"nac_estado": "Sí, en octubre"}) == "seguimiento_nacionalidad"
    assert tramites.vias_sugeridas_por_perfil("nacionalidad", {"nac_estado": "no la he presentado"}) == "nacionalidad_residencia"


def test_maximo_diez_preguntas_y_sin_datos_penales():
    for preguntas in tramites.ONBOARDING_QUESTIONS.values():
        assert len(preguntas) <= 10
        texto = " ".join(preguntas.values()).lower()
        assert "antecedentes" not in texto and "salud pública" not in texto


def test_fechas_en_texto_libre(fecha):
    assert fecha_en_texto("Sí, el 10/10/2026") == date(2026, 10, 10)
    assert fecha_en_texto("en octubre de 2026") == date(2026, 10, 1)
    assert fecha_en_texto("hace dos meses") == date(2026, 10, 12)
    assert fecha_en_texto("no me acuerdo") is None
    assert "63 días" in contexto_fecha_solicitud("el 10/10/2026")


def test_identidad_segun_fecha_y_via():
    antes = normativa.contexto_identidad({}, date(2027, 1, 16))
    despues = normativa.contexto_identidad({}, date(2027, 1, 17))
    assert "RD 889/2022, Artículo 13" in antes and "RD 1074/2026, Artículo 11" in antes
    assert "RD 889/2022" not in despues and "TIE vigente" in despues
    for txt in (antes, despues):
        assert "No es requisito residir en España" in txt and "pasaporte o NIE" in txt
    assert normativa.contexto_identidad({"chosen_path": "convalidacion_estudios"}, date(2027, 2, 1)) == ""
