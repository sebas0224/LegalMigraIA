#!/bin/sh
# Primera vez: descarga los PDF del BOE y crea la base vectorial (tarda unos minutos).
set -e
if [ -z "$SKIP_INGEST" ] && [ "$VECTOR_BACKEND" != "supabase" ] && [ ! -f chroma_db/chroma.sqlite3 ]; then
  echo "Base vectorial vacía: descargando el BOE e indexando..."
  python download_boe.py
  python ingest.py --reset
fi
exec "$@"
