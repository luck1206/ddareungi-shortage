"""Build a station_id -> (nx, ny) lookup from audited snapshots."""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/interim/station_grid_output/station_grid.csv")
    parser.add_argument("--forecast", type=Path, default=ROOT / "data/interim/forecast.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/interim/station_grid.csv")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Existing output preserved: {args.output}")
    df = pd.read_csv(args.input, dtype={"station_id": "string"}, keep_default_na=False)
    cols = ["station_id", "nx", "ny"]
    if df.empty or df["station_id"].str.strip().eq("").any():
        raise ValueError("Empty input or station ID")
    if df.duplicated(["station_id", "source_month"]).any():
        raise ValueError("Duplicate station/snapshot keys")
    for col in ["nx", "ny"]:
        v = pd.to_numeric(df[col], errors="raise")
        if v.isna().any() or not (v % 1 == 0).all():
            raise ValueError(f"Invalid grid column: {col}")
        df[col] = v.astype("int64")
    if not df["location_status"].eq("ok").all():
        raise ValueError("Unresolved location errors")
    result = df[cols].drop_duplicates().sort_values("station_id").reset_index(drop=True)
    if result["station_id"].duplicated().any():
        raise ValueError("A station ID maps to multiple grids; resolve before collapsing")
    grids = pd.read_csv(args.forecast, usecols=["nx", "ny"]).drop_duplicates()
    coverage = result.merge(grids, on=["nx", "ny"], how="left", indicator=True, validate="many_to_one")
    if not coverage["_merge"].eq("both").all():
        raise ValueError("Some stations fall outside forecast grids")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never overwrite the existing source or output.
    with args.output.open("x", encoding="utf-8-sig", newline="") as out:
        result.to_csv(out, index=False, na_rep="")
    print("Snapshot rows:", len(df))
    print("Unique station IDs:", len(result))
    print("Duplicate station IDs:", result["station_id"].duplicated().sum())
    print("Used grids:", len(result[["nx", "ny"]].drop_duplicates()))
    print("Saved:", args.output)

if __name__ == "__main__":
    main()
