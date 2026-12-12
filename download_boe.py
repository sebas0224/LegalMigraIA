# Descarga los PDF consolidados del BOE listados en sources.json (si no existen ya).
# Uso: python download_boe.py            -> descarga los que falten
#      python download_boe.py --force    -> vuelve a descargar todos (para coger la última consolidación)
import argparse
import json
import os
import urllib.request

URL = "https://www.boe.es/buscar/pdf/{year}/{boe}-consolidado.pdf"


def main(force: bool = False):
    with open("sources.json", encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    for s in sources:
        if os.path.exists(s["file"]) and not force:
            print(f"OK  {s['file']} (ya existe)")
            continue
        url = URL.format(year=s["boe"].split("-")[2], boe=s["boe"])
        print(f"GET {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "LegalMigraIA/1.7"})
        with urllib.request.urlopen(req, timeout=120) as r, open(s["file"], "wb") as out:
            out.write(r.read())
        print(f"OK  {s['file']} ({os.path.getsize(s['file']) // 1024} KB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    main(p.parse_args().force)
