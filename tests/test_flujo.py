import graph_es
import informe
import normativa
from tests.conftest import conversar


def articulos(estado):
    vistos = []
    for d in estado.get("documents") or []:
        par = (d.metadata["norma_id"], d.metadata["articulo"])
        if par not in vistos:
            vistos.append(par)
    return vistos


def test_extranjeria_diez_preguntas_y_cuadro(llm_simulado, fecha):
    perfil, n, diag, estado = conversar("quiero renovar mi TIE", {"tipo_autorizacion": "cuenta ajena"}, "renovacion_tie")
    assert perfil["ambito"] == "extranjeria" and n == 10
    assert "### Cuadro comparativo" in diag and "| # | Vía |" in diag
    assert "### Detalle de cada opción" in diag
    assert articulos(estado)[:3] == [("RD_1155_2024", "Artículo 80"), ("RD_1155_2024", "Artículo 81"),
                                     ("RD_1155_2024", "Artículo 209")]
    assert "Estás hablando" not in estado["generation"]  # el aviso de IA lo pone la app; aquí el aviso legal
    assert "inteligencia artificial" in estado["generation"]


def test_consulta_inicial_se_conserva(llm_simulado, fecha):
    conversar("necesito renovar, me caduca pronto", {"tipo_autorizacion": "cuenta ajena"}, "renovacion_tie")
    rutas = [p for p in llm_simulado.prompts if "RUTAS:" in p][-1]
    assert "CONSULTA DEL USUARIO: «necesito renovar, me caduca pronto»" in rutas
    gen = [p for p in llm_simulado.prompts if "Fecha de hoy" in p][-1]
    assert "necesito renovar, me caduca pronto" in gen


def test_homologacion_antes_y_despues(llm_simulado, fecha):
    resp = {"hom_titulo": "Enfermería, Colombia", "hom_solicitud_previa": "No", "hom_preferente": "ninguna"}
    _, n, diag, estado = conversar("quiero homologar mi título", resp, "homologacion_titulo")
    assert n == 5 and "RD 889/2022" in diag
    assert ("RD_889_2022", "Artículo 18") in articulos(estado)
    rutas = [p for p in llm_simulado.prompts if "RUTAS:" in p][-1]
    assert "Anexo de profesiones reguladas" in rutas and "Enfermero" in rutas

    fecha("2027-03-01")
    _, _, _, estado = conversar("quiero homologar mi título", resp, "homologacion_titulo")
    normas = {d.metadata["norma_id"] for d in estado["documents"]}
    assert normas == {"RD_1074_2026"}


def test_nacionalidad_seguimiento(llm_simulado, fecha):
    perfil, n, diag, estado = conversar(
        "presenté la nacionalidad hace 2 meses y no me han dicho nada",
        {"nac_estado": "Sí, el 10/10/2026, en tramitación"}, "seguimiento_nacionalidad")
    assert perfil["ambito"] == "nacionalidad" and n == 5
    assert ("RD_1004_2015", "Artículo 11") in articulos(estado)
    gen = [p for p in llm_simulado.prompts if "Fecha de hoy" in p][-1]
    assert "han pasado 63 días" in gen


def test_pregunta_libre_anade_articulos_de_la_via(llm_simulado, fecha):
    perfil, _, _, _ = conversar("quiero estudiar", {"situacion_geografica": "En España"}, "estancia_estudios")
    estado = graph_es.retrieve({"question": "¿cuántas horas puedo trabajar?", "user_profile": perfil})
    assert ("RD_1155_2024", "Artículo 57") in articulos(estado)


def test_ruta_invalida_pide_id(llm_simulado):
    r = graph_es.recommend_paths({"user_profile": {"ambito": "homologacion", "chosen_path": "xyz"}})
    assert "No reconozco esa opción" in r["next_question"]


def test_informe_con_tablas(llm_simulado, fecha):
    perfil, _, _, estado = conversar("quiero renovar mi TIE", {"tipo_autorizacion": "cuenta ajena"}, "renovacion_tie")
    elig = {"results": [{"case_id": "renovacion_tie", "case_name": "Renovación", "eligible": "yes", "why": ["x"]}],
            "recommended": {"case_id": "renovacion_tie", "reason": "r"}}
    md = informe.build_report_md(perfil, elig, estado["generation"], ["RD 1155/2024 · Artículo 80"], normativa.hoy())
    html = informe.to_html(md)
    assert html.count("<table>") == 3  # datos del usuario + cuadro comparativo + requisitos
    assert "Cuadro comparativo" in md


def test_tabla_de_requisitos_en_todos_los_ambitos(llm_simulado, fecha):
    casos = [
        ("quiero renovar mi TIE", {"tipo_autorizacion": "cuenta ajena"}, "renovacion_tie"),
        ("quiero homologar mi título", {"hom_solicitud_previa": "No", "hom_preferente": "ninguna"}, "homologacion_titulo"),
        ("presenté la nacionalidad", {"nac_estado": "Sí, el 10/10/2026"}, "seguimiento_nacionalidad"),
    ]
    for primera, resp, via in casos:
        llm_simulado.prompts.clear()
        conversar(primera, resp, via)
        gen = [p for p in llm_simulado.prompts if "Fecha de hoy" in p][-1]
        assert "| Requisito | Estado | Comentario |" in gen, via
        assert "### Resumen" in gen and "### Pasos" in gen and "### Datos que necesito" in gen


def test_modelos_inventados():
    ctx = "deberá solicitarse, en modelo oficial ... formulario EX-17"
    assert graph_es.quitar_modelos_inventados("Rellena la solicitud (modelo 030).", ctx) == "Rellena la solicitud."
    assert graph_es.quitar_modelos_inventados("Paga la tasa modelo 790.", ctx) == "Paga la tasa modelo oficial."
    assert graph_es.quitar_modelos_inventados("Usa el formulario EX-17.", ctx) == "Usa el formulario EX-17."
