"""Step 1 - acquire the MIT-BIH Arrhythmia Database from PhysioNet.

Downloads the 44 non-paced records of the de Chazal inter-patient split
(DS1 for training, DS2 for testing) as WFDB files under ``data/raw``.
Downloads are resumable: records that already exist are skipped, and any
network failure is retried with exponential back-off.

Usage
-----
    python -m src.download_data              # does nothing if data present
    python -m src.download_data --force      # re-download everything
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import wfdb

from src.config import DATA_RAW, DS1, DS2

PHYSIONET_DB = "mitdb"


def _record_present(rec: str) -> bool:
    return all((DATA_RAW / f"{rec}{ext}").exists() for ext in (".dat", ".hea", ".atr"))


def download_record(rec: str, retries: int = 4) -> None:
    if _record_present(rec):
        print(f"  [skip] {rec} already present")
        return
    for attempt in range(1, retries + 1):
        try:
            wfdb.dl_files(
                PHYSIONET_DB,
                str(DATA_RAW),
                [f"{rec}.dat", f"{rec}.hea", f"{rec}.atr"],
            )
            print(f"  [ok]   {rec}")
            return
        except Exception as exc:                     # noqa: BLE001 - network flakiness
            wait = 2 ** attempt
            print(f"  [retry {attempt}/{retries}] {rec}: {type(exc).__name__} -> wait {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"could not download record {rec} after {retries} attempts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="delete and re-download")
    args = ap.parse_args()

    records = DS1 + DS2
    print(f"Downloading {len(records)} MIT-BIH records to {DATA_RAW}")
    for rec in records:
        if args.force:
            for ext in (".dat", ".hea", ".atr"):
                p = DATA_RAW / f"{rec}{ext}"
                if p.exists():
                    p.unlink()
        download_record(rec)

    present = sorted(p.stem for p in Path(DATA_RAW).glob("*.hea"))
    print(f"\nDone. {len(present)} header files in {DATA_RAW}")


if __name__ == "__main__":
    main()
