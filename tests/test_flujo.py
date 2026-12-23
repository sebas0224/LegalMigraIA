from langchain_core.documents import Document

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
    assert n == 6 and "RD 889/2022" in diag
    assert ("RD_889_2022", "Artículo 18") in articulos(estado)
    rutas = [p for p in llm_simulado.prompts if "RUTAS:" in p][-1]
    assert "Anexo de profesiones reguladas" in rutas and "Enfermero" in rutas

    fecha("2027-03-01")
    _, _, _, estado = conversar("quiero homologar mi título", resp, "homologacion_titulo")
    normas = {d.metadata["norma_id"] for d in estado["documents"]}
    assert normas == {"RD_1074_2026"}


def test_homologacion_pregunta_residencia_y_tie(llm_simulado, fecha):
    resp = {"hom_titulo": "Enfermería, Colombia", "hom_residencia": "Vivo en España, TIE caducado en renovación",
            "hom_solicitud_previa": "No", "hom_preferente": "ninguna"}
    for dia, con_889 in (("2026-12-22", True), ("2027-01-17", False)):
        fecha(dia)
        llm_simulado.prompts.clear()
        conversar("quiero homologar mi título", resp, "homologacion_titulo")
        gen = [p for p in llm_simulado.prompts if "Fecha de hoy" in p][-1]
        assert "Hom residencia: Vivo en España, TIE caducado en renovación" in gen
        assert "obligatoriamente el TIE vigente" in gen
        assert ("Esta norma no menciona el TIE" in gen) is con_889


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


def _fragmentos_falsos(monkeypatch, largos):
    def falso(norma, articulo):
        return [Document(page_content=f"{articulo}#{n} ".ljust(1000), metadata={"norma_id": norma, "articulo": articulo})
                for n in range(largos.get(articulo, 1))]
    monkeypatch.setattr(graph_es, "_fragmentos", falso)


def test_articulo_de_documentacion_llega_entero(monkeypatch, fecha):
    """El art. 11 del RD 1074/2026 ocupa 8 fragmentos; el B2 y la apostilla están en los dos últimos."""
    fecha("2027-02-01")
    _fragmentos_falsos(monkeypatch, {"Artículo 5": 4, "Artículo 11": 8, "Artículo 12": 10, "Artículo 13": 2,
                                     "Artículo 14": 8, "Artículo 17": 4, "Artículo 18": 7})
    perfil = {"ambito": "homologacion", "hom_titulo": "Doctorado", "hom_preferente": "refugio"}
    estado = {"question": "checklist", "user_profile": perfil, "fast_mode": True,
              "articulos_clave": normativa.articulos_clave("homologacion_titulo", perfil)}
    estado.update(graph_es.retrieve(estado))
    docs = graph_es.grade_documents(estado)["documents"]
    textos = [d.page_content.strip() for d in docs]
    assert [t for t in textos if t.startswith("Artículo 11#")] == [f"Artículo 11#{n}" for n in range(8)]
    for art in ("Artículo 5", "Artículo 12", "Artículo 13", "Artículo 14"):  # ninguno desaparece
        assert f"{art}#0" in textos and f"{art}#1" in textos
    assert sum(len(d.page_content) for d in docs) <= graph_es.MAX_CONTEXTO


def test_articulos_completos_si_caben(monkeypatch):
    _fragmentos_falsos(monkeypatch, {"Artículo 1": 9, "Artículo 2": 7})
    docs = graph_es.get_articulos_completos([("X", "Artículo 1"), ("X", "Artículo 2")])
    assert [d.page_content.strip() for d in docs] == (
        [f"Artículo 1#{n}" for n in range(9)] + [f"Artículo 2#{n}" for n in range(7)])


def test_modelos_inventados():
    ctx = "deberá solicitarse, en modelo oficial ... formulario EX-17"
    assert graph_es.quitar_modelos_inventados("Rellena la solicitud (modelo 030).", ctx) == "Rellena la solicitud."
    assert graph_es.quitar_modelos_inventados("Paga la tasa modelo 790.", ctx) == "Paga la tasa modelo oficial."
    assert graph_es.quitar_modelos_inventados("Usa el formulario EX-17.", ctx) == "Usa el formulario EX-17."
