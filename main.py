import argparse

def main():
    parser = argparse.ArgumentParser(description="Legal RAG Assistant (BOE-A-2024-24099)")
    parser.add_argument("--query", type=str, help="The question to ask")
    parser.add_argument("--lang", type=str, choices=["es", "en"], default="es", help="Language for the assistant (es/en)")
    args = parser.parse_args()

    if args.lang == "es":
        from graph_es import build_graph
        print("Using Spanish Graph (graph_es.py)...")
    elif args.lang == "en":
        from graph_en import build_graph
        print("Using English Graph (graph_en.py)...")
    else:
        try:
             from graph import build_graph
             print("Using Default Graph (graph.py)...")
        except ImportError:
             from graph_es import build_graph
             print("Default graph.py not found, using Spanish Graph (graph_es.py)...")

    print("Building Graph...")
    app = build_graph()

    def process_question(q):
        print("Thinking...")
        inputs = {"question": q}
        try:
            final_state = None
            for output in app.stream(inputs):
                for key, value in output.items():
                    final_state = value
            
            if final_state:
                print(f"\nRespuesta: {final_state['generation']}")
            
            if 'documents' in final_state and final_state['documents']:
                print("\nFuentes:")
                seen = set()
                for doc in final_state['documents']:
                    art = doc.metadata.get('articulo', 'Unknown')
                    if art not in seen:
                        print(f"- {art}")
                        seen.add(art)
                        
        except Exception as e:
            print(f"Error: {e}")

    if args.query:
        process_question(args.query)
    else:
        print("Interactive Mode. Type 'exit' to quit.")
        while True:
            q = input("\nPregunta: ")
            if q.lower() in ["exit", "quit", "salir"]:
                break
            process_question(q)

if __name__ == "__main__":
    main()