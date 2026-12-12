"""Modo consola: mismo flujo que la app de Streamlit (perfil -> vía -> respuesta)."""

try:  # carga .env si existe (antes de importar módulos que leen la configuración)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import argparse

from graph_es import build_graph


def main():
    parser = argparse.ArgumentParser(description="LegalMigra IA (consola)")
    parser.add_argument("--query", type=str, help="Primera consulta")
    parser.add_argument("--fast", action="store_true", help="Modo rápido (sin verificación)")
    args = parser.parse_args()

    app = build_graph()
    profile, pending_key = {}, None
    text = args.query or input("Consulta: ")

    while text.lower() not in {"exit", "quit", "salir"}:
        question = text
        if pending_key:
            profile[pending_key], pending_key, question = text, None, ""

        state = {}
        for step in app.stream({"question": question, "user_profile": profile, "fast_mode": args.fast}, stream_mode="updates"):
            for _, output in step.items():
                state.update(output or {})
        profile = state.get("user_profile", profile)

        if state.get("next_question"):
            print(f"\n{state['next_question']}")
            pending_key = state.get("next_key")
        else:
            print(f"\nRespuesta: {state.get('generation', '(sin respuesta)')}")
            fuentes = {f"{d.metadata.get('norma')} · {d.metadata.get('articulo')}" for d in state.get("documents") or []}
            if fuentes:
                print("\nFuentes:\n- " + "\n- ".join(sorted(fuentes)))
        text = input("\n> ")


if __name__ == "__main__":
    main()
