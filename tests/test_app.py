import os

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_consentimiento_y_aviso_ia(llm_simulado, fecha):
    at = AppTest.from_file(os.path.join(RAIZ, "app.py"), default_timeout=60).run()
    assert any("inteligencia artificial" in i.value for i in at.info)
    assert len(at.chat_input) == 0                     # no se puede escribir antes de aceptar
    assert at.button(key="empezar").disabled           # «Empezar» bloqueado sin la casilla
    at.checkbox(key="acepto_privacidad").check().run()
    at.button(key="empezar").click().run()
    assert len(at.chat_input) == 1
    assert "LegalMigra IA" in at.chat_message[0].markdown[0].value  # bienvenida
