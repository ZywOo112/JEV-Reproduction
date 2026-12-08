"""Fetch the reviewed standalone Open-Jev corpora from a pinned release."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

REPO = "ZefanCai/Open-Jev"
REVISION = "341d9338462da1cf56ba57519fb0f3f5258b825f"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
CONFIGS = (
    "citation-control-v1",
    "entity-alignment-control-v1",
    "amount-extraction-control-v1",
    "email-selection-control-v1",
    "phone-extraction-control-v1",
)
SPLITS = ("train", "validation", "calibration", "test", "ood")
METADATA = ("README.md", "LICENSE-DATA", "THIRD_PARTY_NOTICES.md")


def fingerprint(path):
    with path.open("rb") as source:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


def selected_files(manifest):
    if manifest["repo_id"] != REPO:
        raise ValueError("unexpected release repository")
    for config in CONFIGS:
        splits = manifest["configs"][config]["splits"]
        if set(splits) != set(SPLITS):
            raise ValueError(f"unexpected official splits for {config}")
        for split in SPLITS:
            entry = splits[split]
            relative = entry["parquet_path"]
            path = PurePosixPath(relative)
            if path.parent != PurePosixPath("data", config) or not path.name.startswith(f"{split}-"):
                raise ValueError(f"unexpected artifact path {relative}")
            if path.suffix != ".parquet" or set(entry["sources"]) != {config}:
                raise ValueError(f"unexpected artifact source {relative}")
            yield config, split, relative, entry


def fetch(output, relative, expected=None):
    path = output / relative
    if path.exists():
        if expected and fingerprint(path) != expected:
            raise ValueError(f"existing file differs from release: {path}")
        if expected:
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    limit = expected["bytes"] if expected else 1_000_000
    for attempt in range(3):
        temporary = None
        try:
            with urlopen(BASE_URL + relative, timeout=25) as response:
                with NamedTemporaryFile(dir=path.parent, delete=False) as sink:
                    temporary = Path(sink.name)
                    size = 0
                    while block := response.read(1 << 16):
                        size += len(block)
                        if size > limit:
                            raise ValueError(f"unexpected download size for {relative}")
                        sink.write(block)
            if expected and fingerprint(temporary) != expected:
                raise ValueError(f"release fingerprint mismatch for {relative}")
            if path.exists() and fingerprint(path) != fingerprint(temporary):
                raise ValueError(f"existing metadata differs from upstream: {path}")
            temporary.replace(path)
            return path
        except (URLError, TimeoutError) as error:
            if attempt == 2 or isinstance(error, HTTPError) and error.code in {401, 403, 404}:
                status = error.code if isinstance(error, HTTPError) else type(error).__name__
                raise RuntimeError(f"public download failed for {relative}: {status}") from None
            sleep(attempt + 1)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest_path = fetch(args.output, "export-manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = {name: manifest["published_files"][name] for name in METADATA}
    for _, _, name, _ in selected_files(manifest):
        files[name] = manifest["published_files"][name]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for path in executor.map(lambda name: fetch(args.output, name, files[name]), files):
            print(path.relative_to(args.output))
    print(f"{len(files)} verified files, {sum(info['bytes'] for info in files.values())} bytes")


if __name__ == "__main__":
    main()
