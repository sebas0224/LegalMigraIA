"""Envío del informe por correo (SMTP). Se configura con variables de entorno, nunca en el código:

    SMTP_HOST, SMTP_PORT (587 por defecto), SMTP_USER, SMTP_PASSWORD, SMTP_FROM,
    SMTP_STARTTLS (true/false, por defecto true), SMTP_SSL (true para el puerto 465)
    LAWYER_EMAIL  correo del despacho/abogado que recibe copia si la persona lo autoriza

Con Gmail hace falta una "contraseña de aplicación" (no la contraseña normal de la cuenta).
"""

import os
import re
import smtplib
from email.message import EmailMessage
from typing import Iterable, List

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def configurado() -> bool:
    return bool(os.getenv("SMTP_HOST") and os.getenv("SMTP_FROM"))


def correo_despacho() -> str:
    return os.getenv("LAWYER_EMAIL", "").strip()


def email_valido(email: str) -> bool:
    return bool(EMAIL_RE.match((email or "").strip()))


def enviar(destinatarios: Iterable[str], asunto: str, texto: str, adjuntos: List[tuple] = ()) -> None:
    """adjuntos: lista de (nombre_fichero, contenido_str, subtipo_mime), p. ej. ("informe.html", html, "html")."""
    to = [d.strip() for d in destinatarios if email_valido(d)]
    if not to:
        raise ValueError("No hay ningún correo de destino válido.")
    if not configurado():
        raise RuntimeError("El envío de correo no está configurado (SMTP_HOST / SMTP_FROM).")

    msg = EmailMessage()
    msg["Subject"] = asunto
    msg["From"] = os.environ["SMTP_FROM"]
    msg["To"] = ", ".join(to)
    msg.set_content(texto)
    for nombre, contenido, subtipo in adjuntos:
        msg.add_attachment(contenido.encode("utf-8"), maintype="text", subtype=subtipo, filename=nombre)

    host, port = os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587"))
    usar_ssl = os.getenv("SMTP_SSL", "false").lower() == "true"
    with (smtplib.SMTP_SSL(host, port, timeout=30) if usar_ssl else smtplib.SMTP(host, port, timeout=30)) as s:
        if not usar_ssl and os.getenv("SMTP_STARTTLS", "true").lower() == "true":
            s.starttls()
        if os.getenv("SMTP_USER"):
            s.login(os.environ["SMTP_USER"], os.getenv("SMTP_PASSWORD", ""))
        s.send_message(msg)
