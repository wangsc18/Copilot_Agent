"""Download the two upstream research resources used by this experiment."""

import argparse
import json
from pathlib import Path
import zipfile

import requests

ROOT = Path(__file__).resolve().parent
DLR_COMMIT = "edad523fd359764acc56c3bde9abe40ef8578d6f"
CAFUC_RECORD = "https://zenodo.org/api/records/19124264"


def download(url, destination, expected_size=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (expected_size is None or destination.stat().st_size == expected_size):
        print(f"Using {destination}", flush=True)
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url}", flush=True)
    offset = temporary.stat().st_size if temporary.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        if offset and response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("Server returned the wrong download range")
        else:
            offset = 0
        received = offset
        next_report = received + 10_000_000
        with temporary.open("ab" if offset else "wb") as output:
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
                received += len(chunk)
                if received >= next_report:
                    print(f"  {received / 1e6:.0f} MB", flush=True)
                    next_report += 10_000_000
    if expected_size is not None and temporary.stat().st_size != expected_size:
        raise ValueError("Download size does not match the published file size")
    temporary.replace(destination)


def extract_selected(archive_path, destination, predicate):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    count = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not predicate(member.filename):
                continue
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive entry outside destination: {member.filename}")
            archive.extract(member, root)
            count += 1
    print(f"Extracted {count} files to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resource", choices=["dlr", "cafuc2"])
    args = parser.parse_args()
    if args.resource == "dlr":
        archive = ROOT / "data" / "dlr.zip"
        url = f"https://api.github.com/repos/DLR-MO/flight-phase-lstm/zipball/{DLR_COMMIT}"
        download(url, archive)
        extract_selected(archive, ROOT / "vendor", lambda name: True)
    else:
        folder = ROOT / "data" / "cafuc2"
        folder.mkdir(parents=True, exist_ok=True)
        metadata = folder / "zenodo_record.json"
        if metadata.exists():
            record = json.loads(metadata.read_text(encoding="utf-8"))
        else:
            response = requests.get(CAFUC_RECORD, timeout=30)
            response.raise_for_status()
            record = response.json()
        (folder / "zenodo_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        entry = next(item for item in record["files"] if item["key"] == "CAFUC2.zip")
        archive = folder / "CAFUC2.zip"
        download("https://zenodo.org/records/19124264/files/CAFUC2.zip?download=1", archive, entry["size"])
        with zipfile.ZipFile(archive) as source:
            (folder / "archive_files.json").write_text(json.dumps(source.namelist(), indent=2), encoding="utf-8")
        extract_selected(
            archive, folder,
            lambda name: "C172" in name.upper() or name.lower().endswith((".md", ".txt", ".pdf")),
        )


if __name__ == "__main__":
    main()
