import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, Any

import certifi
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.model_selection import train_test_split
from urllib3.util.retry import Retry

from src.hazards import clean_narrative, mask_outcome_terms


MSHA_URL = "https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip"
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("outputs/reports")
SIF_CODES = {"01", "1", "02", "2"}
INVALID_CODES = {"", "?", "NAN", "NONE"}


def build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_and_extract(force: bool = False) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "Accidents.zip"
    txt_path = RAW_DIR / "Accidents.txt"

    if txt_path.exists() and not force:
        print(f"[ingest] Using cached raw file: {txt_path}")
        return txt_path

    print(f"[ingest] Downloading {MSHA_URL} ...")
    session = build_http_session()
    with session.get(MSHA_URL, stream=True, timeout=60, verify=certifi.where()) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    handle.write(chunk)

    print(f"[ingest] Extracting archive to {RAW_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_members = [m for m in zf.namelist() if m.lower().endswith(".txt")]
        if not txt_members:
            raise FileNotFoundError("No .txt file found inside Accidents.zip")
        member = txt_members[0]
        zf.extract(member, RAW_DIR)
        extracted = RAW_DIR / member
        if extracted != txt_path:
            extracted.replace(txt_path)

    print(f"[ingest] Extracted: {txt_path}")
    return txt_path


def normalize_code(value: Any) -> str:
    raw = str(value).strip().upper()
    if raw.endswith(".0"):
        raw = raw[:-2]
    if raw.isdigit() and len(raw) == 1:
        raw = raw.zfill(2)
    return raw


def prepare_dataset(txt_path: Path) -> Dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        txt_path,
        sep="|",
        encoding="latin-1",
        usecols=["DOCUMENT_NO", "NARRATIVE", "DEGREE_INJURY_CD", "DEGREE_INJURY"],
        dtype=str,
        keep_default_na=False,
    )
    raw_total = len(df)
    print(f"[ingest] Raw rows loaded: {raw_total:,}")

    df["DEGREE_INJURY_CD"] = df["DEGREE_INJURY_CD"].apply(normalize_code)
    df["DEGREE_INJURY"] = df["DEGREE_INJURY"].astype(str).str.strip()
    df["NARRATIVE"] = df["NARRATIVE"].apply(clean_narrative)

    code_counts = (
        df.groupby(["DEGREE_INJURY_CD", "DEGREE_INJURY"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    print("\n[ingest] Raw DEGREE_INJURY_CD breakdown:")
    for _, row in code_counts.iterrows():
        print(f"  code={row['DEGREE_INJURY_CD']!r:6s} | count={row['count']:>7,d} | {row['DEGREE_INJURY']}")

    valid_mask = (~df["DEGREE_INJURY_CD"].isin(INVALID_CODES)) & (df["NARRATIVE"].str.len() >= 20)
    df = df.loc[valid_mask].copy()
    after_filter = len(df)

    df["norm_key"] = df["NARRATIVE"].str.lower()
    df = df.drop_duplicates(subset=["norm_key"], keep="first").drop(columns=["norm_key"]).copy()
    after_dedup = len(df)

    df["NARRATIVE_MASKED"] = df["NARRATIVE"].apply(mask_outcome_terms)
    df = df.loc[df["NARRATIVE_MASKED"].str.len() >= 15].copy()
    final_total = len(df)

    df["label"] = df["DEGREE_INJURY_CD"].isin(SIF_CODES).astype(int)
    sif_count = int(df["label"].sum())
    no_injury_count = int((df["DEGREE_INJURY_CD"] == "00").sum())

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=42,
    )

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    summary = {
        "source_url": MSHA_URL,
        "raw_records": raw_total,
        "after_valid_filter": after_filter,
        "after_deduplication": after_dedup,
        "final_records": final_total,
        "duplicates_removed": after_filter - after_dedup,
        "sif_positive_count": sif_count,
        "non_sif_count": final_total - sif_count,
        "sif_prevalence": round(sif_count / final_total, 6),
        "code_00_no_injury_kept": no_injury_count,
        "splits": {
            "train": {"rows": len(train_df), "sif_count": int(train_df["label"].sum())},
            "val": {"rows": len(val_df), "sif_count": int(val_df["label"].sum())},
            "test": {"rows": len(test_df), "sif_count": int(test_df["label"].sum())},
        },
        "degree_injury_breakdown": code_counts.to_dict(orient="records"),
    }

    with open(REPORTS_DIR / "ingest_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"\n[ingest] Saved splits to {PROCESSED_DIR}: "
        f"train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )
    print(
        f"[ingest] Final records={final_total:,} | SIF={sif_count:,} "
        f"({summary['sif_prevalence'] * 100:.2f}%) | Code 00 (No Injury) kept={no_injury_count:,}"
    )
    return summary


def export_raw_csv(txt_path: Path, force: bool = False) -> Path:
    csv_path = txt_path.with_suffix(".csv")
    if csv_path.exists() and not force:
        print(f"[ingest] Raw CSV already exists: {csv_path}")
        return csv_path

    print(f"[ingest] Converting {txt_path} to readable CSV ({csv_path}) ...")
    first_chunk = True
    for chunk in pd.read_csv(
        txt_path,
        sep="|",
        encoding="latin-1",
        dtype=str,
        keep_default_na=False,
        chunksize=50000,
    ):
        chunk.to_csv(
            csv_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8",
        )
        first_chunk = False
    print(f"[ingest] Converted raw dataset to {csv_path}")
    return csv_path


def remask_processed_splits() -> None:
    for split_name in ["train.csv", "val.csv", "test.csv"]:
        split_path = PROCESSED_DIR / split_name
        df = pd.read_csv(split_path, dtype={"DOCUMENT_NO": str, "DEGREE_INJURY_CD": str})
        df["DEGREE_INJURY_CD"] = df["DEGREE_INJURY_CD"].astype(str).str.zfill(2)
        df["NARRATIVE_MASKED"] = df["NARRATIVE"].apply(mask_outcome_terms)
        df.to_csv(split_path, index=False)
        print(f"[ingest] Re-masked {split_path} ({len(df):,} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess MSHA accident data.")
    parser.add_argument("--force", action="store_true", help="Force re-download of Accidents.zip")
    parser.add_argument("--csv-only", action="store_true", help="Only convert raw Accidents.txt to CSV")
    parser.add_argument("--remask", action="store_true", help="Re-apply outcome masking to processed CSV splits")
    args = parser.parse_args()
    if args.remask:
        remask_processed_splits()
        return
    txt_path = download_and_extract(force=args.force)
    export_raw_csv(txt_path, force=args.force)
    if not args.csv_only:
        prepare_dataset(txt_path)


if __name__ == "__main__":
    main()
