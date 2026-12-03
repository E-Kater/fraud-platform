"""Скачивание опубликованного Sparkov v1 с Kaggle; без Kaggle token и новых зависимостей."""

import argparse
import hashlib
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

from src.datasets.prepare import prepare_replay
from src.datasets.sparkov import DIRECTORY

DATASET_REF = "kartik2112/fraud-detection"
SOURCE_URL = f"https://www.kaggle.com/datasets/{DATASET_REF}"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_REF}"
METADATA_URL = "https://www.kaggle.com/api/v1/datasets/list"
FILENAMES = ("fraudTrain.csv", "fraudTest.csv")
EXPECTED_SHA256: dict[str, str] = {
    "fraudTrain.csv": "fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d",
    "fraudTest.csv": "12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_files(directory: Path, manifest: dict[str, object]) -> dict[str, object]:
    recorded = manifest.get("replay", {})
    replay: dict[str, object] = {}
    for source_name, name in zip(FILENAMES, ("train.csv", "test.csv"), strict=True):
        path = directory / name
        saved = recorded.get(name) if isinstance(recorded, dict) else None
        if path.exists() and isinstance(saved, dict):
            if sha256(path) != saved["sha256"]:
                raise ValueError(f"Изменён {name}; используйте отдельный --directory")
            replay[name] = saved
        else:
            logging.getLogger(__name__).info("Сортировка %s на диске", source_name)
            replay[name] = {**prepare_replay(directory / source_name, path), "sha256": sha256(path)}
    manifest["replay"] = replay
    (directory / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def download(directory: Path = DIRECTORY) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "source.json"
    if manifest_path.exists() and all((directory / name).is_file() for name in FILENAMES):
        manifest: dict[str, object] = json.loads(manifest_path.read_text())
        recorded_hashes = manifest["sha256"]
        for name in FILENAMES:
            actual = sha256(directory / name)
            if not isinstance(recorded_hashes, dict) or actual != recorded_hashes[name]:
                raise ValueError(
                    f"Изменён {name}; используйте отдельный --directory для новой загрузки"
                )
            if name in EXPECTED_SHA256 and actual != EXPECTED_SHA256[name]:
                raise ValueError(f"{name} не соответствует закреплённому Sparkov v1")
        return prepare_files(directory, manifest)
    logger = logging.getLogger(__name__)
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120, connect=30)) as client:
        response = client.get(METADATA_URL, params={"search": DATASET_REF})
        response.raise_for_status()
        metadata = next(item for item in response.json() if item["ref"] == DATASET_REF)
        if metadata["currentVersionNumber"] != 1:
            raise ValueError("Версия Kaggle изменилась: этот адаптер закреплён на v1")
        if metadata["licenseName"] != "CC0: Public Domain":
            raise ValueError("Изменились условия источника; загрузка остановлена")
        with TemporaryDirectory(prefix=".download-", dir=directory) as temporary:
            staging = Path(temporary)
            archive = staging / "source.zip"
            with client.stream("GET", DOWNLOAD_URL) as stream, archive.open("wb") as target:
                stream.raise_for_status()
                received = 0
                progress = 0
                for block in stream.iter_bytes(1024 * 1024):
                    target.write(block)
                    received += len(block)
                    if received // (32 * 1024 * 1024) > progress:
                        progress = received // (32 * 1024 * 1024)
                        logger.info("Скачано %.0f MiB", received / 1024**2)
            hashes: dict[str, str] = {}
            with ZipFile(archive) as source:
                for name in FILENAMES:
                    # Copy only the two expected members, never arbitrary archive paths.
                    members = [
                        item for item in source.infolist() if Path(item.filename).name == name
                    ]
                    if len(members) != 1:
                        raise ValueError(f"В архиве ожидается ровно один {name}")
                    path = staging / name
                    with source.open(members[0]) as member, path.open("wb") as target:
                        shutil.copyfileobj(member, target, 1024 * 1024)
                    hashes[name] = sha256(path)
                    if name in EXPECTED_SHA256 and hashes[name] != EXPECTED_SHA256[name]:
                        raise ValueError(f"SHA-256 {name} не соответствует Sparkov v1")
            manifest = {
                "dataset": DATASET_REF,
                "version": 1,
                "source_url": SOURCE_URL,
                "download_url": DOWNLOAD_URL,
                "license": metadata["licenseName"],
                "description": metadata["subtitle"],
                "provenance": "Published Sparkov simulation; not real bank customer transactions",
                "downloaded_at_utc": datetime.now(UTC).isoformat(),
                "archive_bytes": received,
                "sha256": hashes,
                "files": {name: (staging / name).stat().st_size for name in FILENAMES},
            }
            for name in FILENAMES:
                (staging / name).replace(directory / name)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return prepare_files(directory, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(download(args.directory), indent=2))


if __name__ == "__main__":
    main()
