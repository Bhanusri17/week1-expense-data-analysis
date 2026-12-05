from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = {"id", "date", "category", "description", "amount"}

def clean_expenses(data: pd.DataFrame) -> pd.DataFrame:
    """Clean expense records using documented, deterministic rules."""
    missing_columns = REQUIRED_COLUMNS - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = data.copy()
    if df.empty:
        return pd.DataFrame(columns=["id", "date", "category", "description", "amount"])

    # Normalize text fields and treat blank strings as missing.
    for column in ["id", "category", "description"]:
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].replace("", pd.NA)

    # IDs identify transactions: keep the first occurrence of each ID.
    df = df.dropna(subset=["id"])
    df = df.drop_duplicates(subset=["id"], keep="first")

    # Dates are required for a valid expense record; discard invalid/missing dates.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Convert amounts to numbers; replace missing/invalid amounts with the median.
    df["amount"] = df["amount"].replace(r"^\\s*$", np.nan, regex=True)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    valid_amounts = df["amount"].dropna()
    replacement = float(valid_amounts.median()) if not valid_amounts.empty else 0.0
    df["amount"] = df["amount"].fillna(replacement)

    # Missing categories/descriptions receive explicit labels.
    df["category"] = df["category"].fillna("Unknown")
    df["description"] = df["description"].fillna("No description")

    # Expenses cannot be negative. Reject negative amounts rather than silently changing them.
    df = df[df["amount"] >= 0].copy()

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["amount"] = df["amount"].astype(float)
    return df[["id", "date", "category", "description", "amount"]].reset_index(drop=True)


def analyze_and_save(cleaned: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_dir / "clean.csv", index=False)

    totals = (cleaned.groupby("category", as_index=False)["amount"]
              .sum()
              .sort_values("amount", ascending=False))
    totals.to_csv(output_dir / "category_totals.csv", index=False)

    plt.figure(figsize=(9, 5))
    if totals.empty:
        plt.text(0.5, 0.5, "No expense data available", ha="center", va="center")
        plt.axis("off")
    else:
        bars = plt.bar(totals["category"], totals["amount"])
        plt.bar_label(bars, fmt="%.2f", padding=3)
        plt.xlabel("Expense Category")
        plt.ylabel("Total Expense")
        plt.title("Category-wise Expense Totals")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
    plt.savefig(output_dir / "expense_chart.png", dpi=150, bbox_inches="tight")
    plt.close()
    return totals


def main():
    project_dir = Path(__file__).resolve().parent
    source = project_dir / "expenses.csv"
    if not source.exists():
        raise FileNotFoundError("expenses.csv was not found in the project folder.")

    original = pd.read_csv(source)
    cleaned = clean_expenses(original)
    totals = analyze_and_save(cleaned, project_dir)

    print("\nOriginal records:", len(original))
    print("Cleaned records:", len(cleaned))
    print("\nCategory-wise expense totals:")
    print(totals.to_string(index=False))
    print("\nCreated: clean.csv, category_totals.csv, expense_chart.png")


if __name__ == "__main__":
    main()
