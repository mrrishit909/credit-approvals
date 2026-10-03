"""Step 1: the UCI "Credit Approval" dataset (Quinlan): 690 credit card applications, 15 attributes with meaningless names (A1 to A15) and the outcome (+ approved, - refused).

    ./venv/bin/python download.py   -> data/crx.data, data/crx.names, results/pull.json

UCI Machine Learning Repository, dataset 27, licence CC BY 4.0. The bank hid the real attribute names and values to protect confidentiality.
"""
import hashlib
import io
import json
import ssl
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
URL = "https://archive.ics.uci.edu/static/public/27/credit+approval.zip"
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    blob = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-portfolio (Rishit Raj Mathur)"}), context=CTX, timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(blob))
    for name in ("crx.data", "crx.names"):
        (HERE / "data" / name).write_bytes(z.read(name))
    raw = (HERE / "data" / "crx.data").read_bytes()
    info = {"pulled": date.today().isoformat(), "url": URL, "files_in_zip": z.namelist(), "rows": raw.count(b"\n"), "sha256": hashlib.sha256(raw).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
