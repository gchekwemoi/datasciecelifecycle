"""Reproducible acquisition script for Global Findex 2025 (2024 wave) East Africa microdata."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SEED = 42
np.random.seed(SEED)

ROOT_DIR = Path(__file__).resolve().parent.parent
SUPPORT_DIR = ROOT_DIR / "Supporting files"
RAW_DL_DIR = SUPPORT_DIR / "raw_downloads"
METADATA_PATH = SUPPORT_DIR / "collection_metadata.json"
OUTPUT_RAW_CSV = ROOT_DIR / "B38630_B38626_raw.csv"

FINDEX_ZIP_URL = "https://microdata.worldbank.org/index.php/catalog/7860/download/351890"
FINDEX_ZIP_PATH = RAW_DL_DIR / "WLD_2024_FINDEX_v02_M_CSV.zip"

TARGET_COUNTRIES = ["UGA", "KEN", "TZA", "COD", "ETH"]

# Core identifiers, weights, outcome, pre-outcome predictors, and descriptive barrier vars
CANDIDATE_COLUMNS = [
    # Context & weighting
    "year",
    "economy",
    "economycode",
    "regionwb",
    "wgt",
    # Outcome and formal/mobile breakdown
    "account",
    "account_fin",
    "account_mob",
    # Leakage-free predictors
    "female",
    "age",
    "educ",
    "inc_q",
    "emp_in",
    "urbanicity",
    "con1",          # Owns a mobile phone
    "internet_use",  # Used internet in past 3 months
    "fin46",         # Foundational ID ownership
    "con9",          # Type of phone
    "con14",         # Can read a text message
    "con16",         # Sent a text message
    "con21",         # Received scam text or call
    "fin24a",        # Difficulty of emergency funds in 30 days
    "fin24c",        # Experienced natural disaster / severe weather event
    "fin32",         # Received wage payment
    "fin42",         # Received agricultural payment
    "fin45",         # Greatest financial worry
    # Account-contingent barriers / fraud items (retained for EDA & Part C linkage ONLY, not ML predictors)
    "fin11a",
    "fin11b",
    "fin11c",
    "fin11d",
    "fin11f",
    "fin14a",
    "fin14b",
    "fin14c",
    "fin14d",
    "fin14e",
    "fin13e",
    "fin13f",
    "con22",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_zip(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Using cached archive: {dest}")
        return False

    print(f"Downloading {url} ...")
    headers = {"User-Agent": "Mozilla/5.0 (UCU MSc Data Science Academic Research)"}
    resp = requests.get(url, headers=headers, timeout=120, stream=True)
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    print(f"Saved {dest.stat().st_size:,} bytes to {dest}")
    return True


def main() -> None:
    downloaded_now = download_zip(FINDEX_ZIP_URL, FINDEX_ZIP_PATH)
    zip_sha256 = sha256_file(FINDEX_ZIP_PATH)

    with zipfile.ZipFile(FINDEX_ZIP_PATH, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"No CSV found inside {FINDEX_ZIP_PATH}: {zf.namelist()}")
        target_csv = csv_names[0]
        print(f"Reading {target_csv} from zip archive...")
        with zf.open(target_csv) as fh:
            df_full = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), low_memory=False)

    print(f"Full global dataset shape: {df_full.shape}")
    df_full.columns = [c.strip() for c in df_full.columns]

    if "economycode" not in df_full.columns:
        raise KeyError("Expected column 'economycode' not found in CSV.")

    econ_norm = df_full["economycode"].astype(str).str.strip().str.upper()
    df_ea = df_full[econ_norm.isin(TARGET_COUNTRIES)].copy()
    df_ea["economycode"] = econ_norm.loc[df_ea.index]

    present_countries = sorted(df_ea["economycode"].unique().tolist())
    missing_countries = [c for c in TARGET_COUNTRIES if c not in present_countries]
    print(f"Filtered East Africa shape: {df_ea.shape}")
    print("Country counts:\n", df_ea["economycode"].value_counts().to_dict())

    if missing_countries:
        raise RuntimeError(f"Missing expected countries in CSV: {missing_countries}")
    if len(df_ea) < 4000:
        raise RuntimeError(f"Filtered row count {len(df_ea)} is below 4,000 minimum.")

    # De-identification: drop wpid_random (Gallup respondent ID) and assign sequential anonymous resp_id
    df_ea = df_ea.sort_values(["economycode", "wpid_random"] if "wpid_random" in df_ea.columns else ["economycode"]).reset_index(drop=True)
    if "wpid_random" in df_ea.columns:
        df_ea = df_ea.drop(columns=["wpid_random"])

    available_cols = [c for c in CANDIDATE_COLUMNS if c in df_ea.columns]
    missing_cols = [c for c in CANDIDATE_COLUMNS if c not in df_ea.columns]
    if missing_cols:
        print(f"Note: candidate columns absent in CSV: {missing_cols}")

    df_out = df_ea[available_cols].copy()
    df_out.insert(0, "resp_id", [f"EA2024_{i + 1:05d}" for i in range(len(df_out))])

    df_out.to_csv(OUTPUT_RAW_CSV, index=False, encoding="utf-8")
    raw_csv_sha256 = sha256_file(OUTPUT_RAW_CSV)
    print(f"Wrote {OUTPUT_RAW_CSV} ({len(df_out):,} rows x {df_out.shape[1]} cols)")

    # Load existing metadata if present so text collection metadata is preserved
    metadata: dict = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    metadata["structured"] = {
        "source_name": "World Bank Global Findex Database 2025 (2024 wave), Global Microdata",
        "catalog_id": "WLD_2024_FINDEX_v02_M",
        "catalog_url": "https://microdata.worldbank.org/catalog/7860",
        "download_url": FINDEX_ZIP_URL,
        "collection_utc": datetime.now(timezone.utc).isoformat(),
        "downloaded_fresh": downloaded_now,
        "zip_filename": target_csv,
        "zip_sha256": zip_sha256,
        "output_file": OUTPUT_RAW_CSV.name,
        "output_sha256": raw_csv_sha256,
        "seed": SEED,
        "global_rows": int(len(df_full)),
        "filtered_rows": int(len(df_out)),
        "filtered_cols": int(df_out.shape[1]),
        "country_counts": {k: int(v) for k, v in df_out["economycode"].value_counts().to_dict().items()},
        "missing_candidate_cols": missing_cols,
        "deidentification": "Dropped wpid_random (Gallup World Poll ID); replaced with sequential EA2024_XXXXX key.",
        "license_note": "World Bank Microdata Direct Access; academic research use with mandatory citation.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Updated {METADATA_PATH}")


if __name__ == "__main__":
    main()
