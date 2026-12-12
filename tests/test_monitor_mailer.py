import json

import boe_monitor
import mailer

SUMARIO = {"status": {"code": "200"}, "data": {"sumario": {"diario": [{"seccion": [
    {"codigo": "1", "nombre": "I. Disposiciones generales", "departamento": [
        {"codigo": "1", "nombre": "MINISTERIO DE INCLUSIÓN", "epigrafe": [
            {"nombre": "Extranjeros", "item": {"identificador": "BOE-A-2026-1", "url_html": "u1",
                                              "titulo": "Real Decreto por el que se modifica el Reglamento de extranjería"}}]}]},
    {"codigo": "3", "nombre": "III. Otras disposiciones", "departamento": [
        {"codigo": "2", "nombre": "MINISTERIO X", "item": [
            {"identificador": "BOE-A-2026-2", "titulo": "Ayudas a la pesca", "url_html": "u2"}]}]}]}]}}}


def test_items_del_sumario_y_filtro():
    items = list(boe_monitor.items_sumario(SUMARIO))
    assert {i["id"] for i in items} == {"BOE-A-2026-1", "BOE-A-2026-2"}
    relevantes = [i for i in items if boe_monitor.relevante(i["titulo"])]
    assert [i["id"] for i in relevantes] == ["BOE-A-2026-1"]
    assert relevantes[0]["seccion"] == "I. Disposiciones generales"


def test_detecta_nueva_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sources.json").write_text(json.dumps({"sources": [
        {"id": "N1", "boe": "BOE-A-1", "file": "n1.pdf", "cita": "Norma 1"}]}), encoding="utf-8")
    version = {"v": "20261101T000000Z"}

    def falso(url):
        if "/sumario/" in url:
            return None
        return {"data": [{"fecha_actualizacion": version["v"], "estatus_derogacion": "N"}]}

    monkeypatch.setattr(boe_monitor, "http_json", falso)
    monkeypatch.setattr(boe_monitor, "reindexar", lambda i, f: "reindexada")
    monkeypatch.setattr(boe_monitor, "ESTADO_PATH", str(tmp_path / "estado.json"))
    monkeypatch.setattr(boe_monitor, "INFORME_PATH", str(tmp_path / "novedades.md"))
    assert "Primera ejecución" in boe_monitor.main()
    version["v"] = "20261212T000000Z"
    texto = boe_monitor.main()
    assert "Norma 1" in texto and "nueva versión consolidada" in texto and "reindexada" in texto


def test_mailer_envia_con_adjunto(monkeypatch):
    enviados = []

    class SMTPFalso:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            pass

        def login(self, *a):
            pass

        def send_message(self, msg):
            enviados.append(msg)

    monkeypatch.setenv("SMTP_HOST", "smtp.test")
    monkeypatch.setenv("SMTP_FROM", "app@test.es")
    monkeypatch.setattr(mailer.smtplib, "SMTP", SMTPFalso)
    mailer.enviar(["persona@test.es", "no-es-un-correo"], "Asunto", "Texto", [("informe.html", "<p>x</p>", "html")])
    assert enviados[0]["To"] == "persona@test.es"
    assert [p.get_filename() for p in enviados[0].iter_attachments()] == ["informe.html"]
