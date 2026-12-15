"""Fetch only selected C172 sorties from the public ZIP using HTTP byte ranges."""

import argparse
import io
import json
from pathlib import Path
import re
import zipfile

import requests

ROOT = Path(__file__).resolve().parent / "data" / "cafuc2"
URL = "https://zenodo.org/api/records/19124264/files/CAFUC2.zip/content"


class RemoteZip(io.RawIOBase):
    def __init__(self, size):
        self.size = size
        self.position = 0
        self.session = requests.Session()
        self.cache = []
        self.prefix = ROOT / "CAFUC2.zip.part"

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.position + count)
        start = self.position
        if end <= start:
            return b""
        if self.prefix.exists() and end <= self.prefix.stat().st_size:
            with self.prefix.open("rb") as local:
                local.seek(start)
                result = local.read(end - start)
        else:
            cached = next(((a, b) for a, b in self.cache if a <= start and end <= a + len(b)), None)
            if cached is None:
                # Cache headers and neighboring entries along with compressed data.
                request_end = min(self.size, max(end, start + 65536))
                cache_path = ROOT / "ranges" / f"{start}-{request_end}.bin"
                if cache_path.exists():
                    payload = cache_path.read_bytes()
                else:
                    for attempt in range(3):
                        try:
                            with self.session.get(URL, headers={"Range": f"bytes={start}-{request_end - 1}"}, timeout=(25, 45)) as response:
                                response.raise_for_status()
                                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                                    raise ValueError("Server did not honor the requested ZIP range")
                                payload = response.content
                            break
                        except requests.RequestException:
                            if attempt == 2:
                                raise
                            print(f"Retry range {start}-{request_end}", flush=True)
                if len(payload) != request_end - start:
                    raise ValueError("Incomplete ZIP range")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(payload)
                cached = (start, payload)
                self.cache = (self.cache + [cached])[-3:]
            result = cached[1][start - cached[0]:end - cached[0]]
        self.position = end
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sorties-per-model", type=int, default=6)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    record = json.loads((ROOT / "zenodo_record.json").read_text(encoding="utf-8"))
    size = next(x["size"] for x in record["files"] if x["key"] == "CAFUC2.zip")
    remote = RemoteZip(size)
    remote.seek(size - 65536)
    remote.read(65536)
    with zipfile.ZipFile(remote) as archive:
        entries = archive.infolist()
        (ROOT / "archive_files.json").write_text(json.dumps([e.filename for e in entries], indent=2), encoding="utf-8")
        selected = []
        for model in ("C172R", "C172S"):
            normal = sorted([e for e in entries if f"normal_data/{model}/" in e.filename and e.filename.endswith(".csv")], key=lambda e: int(re.search(r"\d+", Path(e.filename).stem).group()))
            ids = {int(re.search(r"\d+", Path(e.filename).stem).group()) for e in normal[:args.sorties_per_model]}
            for entry in entries:
                if entry.filename.endswith(".csv") and (f"normal_data/{model}/" in entry.filename or f"clean_data_{model}/" in entry.filename):
                    match = re.search(r"\d+", Path(entry.filename).stem)
                    if match and int(match.group()) in ids:
                        selected.append(entry)
        selected.sort(key=lambda entry: entry.header_offset)
        print(f"Selected {len(selected)} files, {sum(e.compress_size for e in selected) / 1e6:.1f} MB compressed", flush=True)
        if args.list_only:
            print("\n".join(e.filename for e in selected[:8]), flush=True)
            return
        for index, entry in enumerate(selected):
            destination = (ROOT / entry.filename).resolve()
            if not destination.is_relative_to(ROOT.resolve()):
                raise ValueError("ZIP path escapes extraction folder")
            if not destination.exists() or destination.stat().st_size != entry.file_size:
                payload = archive.read(entry)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
            print(f"{index + 1}/{len(selected)} {entry.filename}", flush=True)
    (ROOT / "subset.json").write_text(json.dumps({"sorties_per_model": args.sorties_per_model, "files": [e.filename for e in selected]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
