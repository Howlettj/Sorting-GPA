"""Keep only the known raw schema columns from the source dataset, dropping anything else."""
import pandas as pd

INPUT_PATH = "data/raw/synthetic_foundry_orders.csv"
OUTPUT_PATH = "data/raw/foundry_orders_selected_columns.csv"

KEEP_COLUMNS = [
    "FoundryPattern", "OrderNumber", "BasicStartDate", "BasicFinishDate",
    "ActualStartDate", "ActualFinishDate", "CastSize", "QtyTarget", "Material",
    "MaterialDescription", "MetalType", "MaterialSpec", "PourWeigh", "ActualHours",
    "EstHours", "Project",
]


def main():
    df = pd.read_csv(INPUT_PATH)

    missing = [c for c in KEEP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found in {INPUT_PATH}: {missing}")

    extra = [c for c in df.columns if c not in KEEP_COLUMNS]
    df = df[KEEP_COLUMNS]
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Kept {len(KEEP_COLUMNS)} columns, dropped {len(extra)}: {extra or 'none'}")
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
