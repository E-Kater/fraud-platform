"""Экспорт SQL-датасета в Parquet для Feast."""

import argparse
import logging
from pathlib import Path

from src.features.build_dataset import OUTPUT_PATH, export_for_feast
from src.features.feast_schema import FEAST_PARQUET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--output", type=Path, default=FEAST_PARQUET)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    export_for_feast(args.dataset, args.output)


if __name__ == "__main__":
    main()
