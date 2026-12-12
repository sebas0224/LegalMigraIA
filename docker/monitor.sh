#!/bin/sh
# Revisa el BOE una vez al día (a la hora MONITOR_HORA, por defecto 07:00, hora del contenedor).
HORA="${MONITOR_HORA:-07:00}"
mkdir -p /app/estado
# Espera a que la app haya creado la base vectorial la primera vez
while [ ! -f chroma_db/chroma.sqlite3 ]; do sleep 60; done
while true; do
  python boe_monitor.py --dias 2 || echo "boe_monitor falló; se reintenta mañana"
  ahora=$(date +%s)
  proxima=$(date -d "tomorrow $HORA" +%s)
  sleep $((proxima - ahora))
done
