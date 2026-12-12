import ingest
from tests.conftest import TEXTOS


def fuentes():
    return {s["id"]: s for s in ingest.load_sources()}


def etiquetas(norma_id):
    return [d.metadata["articulo"] for d in ingest.parse_text(TEXTOS[norma_id], fuentes()[norma_id])]


def test_referencia_en_minuscula_no_abre_seccion():
    # "según el artículo 52." aparece dentro del art. 57 y no debe crear una sección nueva
    labs = etiquetas("RD_1155_2024")
    assert labs.count("Artículo 52") == 1
    assert "Artículo 57" in labs


def test_indice_no_duplica_articulos():
    labs = etiquetas("RD_1074_2026")
    assert labs.count("Artículo 11") == 1


def test_disposiciones_y_anexo_con_nombre_completo():
    labs = etiquetas("RD_1074_2026")
    assert "Disposición transitoria única" in labs
    assert "Anexo" in labs


def test_capitulo_y_seccion_en_metadatos():
    docs = ingest.parse_text(TEXTOS["RD_1155_2024"], fuentes()["RD_1155_2024"])
    art52 = next(d for d in docs if d.metadata["articulo"] == "Artículo 52")
    assert art52.metadata["capitulo"].startswith("CAPÍTULO II")
    assert art52.metadata["ambito"] == "extranjeria"


def test_rango_de_articulos_del_codigo_civil():
    f = fuentes()["CODIGO_CIVIL"]
    docs = ingest.filtrar_rango(ingest.parse_text(TEXTOS["CODIGO_CIVIL"], f), *f["articulos_rango"])
    assert [d.metadata["articulo"] for d in docs] == ["Artículo 22"]


def test_ids_unicos_y_estables():
    docs = ingest.parse_text(TEXTOS["RD_1155_2024"], fuentes()["RD_1155_2024"])
    trozos = ingest.chunk(docs)
    ids = ingest.chunk_ids(trozos)
    assert len(ids) == len(set(ids))
    assert ids == ingest.chunk_ids(ingest.chunk(ingest.parse_text(TEXTOS["RD_1155_2024"], fuentes()["RD_1155_2024"])))
    assert trozos[0].page_content.startswith("passage: RD 1155/2024")
