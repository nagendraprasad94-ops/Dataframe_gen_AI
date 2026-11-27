from pathlib import Path
from datetime import datetime
import shutil
import pandas as pd

# Location of the working DataFrame
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

ORIGINAL_FILE = DATA_DIR / "original.csv"

DATA_FILE = DATA_DIR / "working.csv"

HISTORY_DIR = DATA_DIR / ".history"
UNDO_DIR = HISTORY_DIR / "undo"
REDO_DIR = HISTORY_DIR / "redo"
# =========================================
# LOAD DATAFRAME
# =========================================

def load_dataframe():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "No dataset loaded. Please upload a CSV file first."
        )

    return pd.read_csv(DATA_FILE)

def initialize_dataset(df):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save untouched original dataset
    df.to_csv(ORIGINAL_FILE, index=False)

    # Create initial working copy
    df.to_csv(DATA_FILE, index=False)

def clear_dataset():
    """Remove the app's dataset, undo/redo history, and generated plots."""
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

# =========================================
# SAVE DATAFRAME WITH UNDO HISTORY
# =========================================

def save_dataframe(df):

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UNDO_DIR.mkdir(parents=True, exist_ok=True)
    REDO_DIR.mkdir(parents=True, exist_ok=True)

    # Save current working version before modification
    if DATA_FILE.exists():

        timestamp = datetime.now().strftime(
            "%Y%m%d%H%M%S%f"
        )

        snapshot = UNDO_DIR / f"{timestamp}.csv"

        shutil.copy2(DATA_FILE, snapshot)

    # A new operation invalidates the redo history
    for file in REDO_DIR.glob("*.csv"):
        file.unlink()

    # Save modified DataFrame
    df.to_csv(DATA_FILE, index=False)
# =========================================
# UNDO DATAFRAME OPERATION
# =========================================

def undo_dataframe():

    if not DATA_FILE.exists():
        raise FileNotFoundError("No working dataset found.")

    snapshots = sorted(UNDO_DIR.glob("*.csv"))

    if not snapshots:
        raise ValueError("Nothing to undo.")

    # Save current version for redo
    REDO_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d%H%M%S%f"
    )

    redo_snapshot = REDO_DIR / f"{timestamp}.csv"

    shutil.copy2(DATA_FILE, redo_snapshot)

    # Restore previous version
    previous_snapshot = snapshots[-1]

    shutil.copy2(previous_snapshot, DATA_FILE)

    previous_snapshot.unlink()

    return pd.read_csv(DATA_FILE)

# =========================================
# REDO DATAFRAME OPERATION
# =========================================

def redo_dataframe():

    if not DATA_FILE.exists():
        raise FileNotFoundError("No working dataset found.")

    snapshots = sorted(REDO_DIR.glob("*.csv"))

    if not snapshots:
        raise ValueError("Nothing to redo.")

    # Save current version for undo
    UNDO_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d%H%M%S%f"
    )

    undo_snapshot = UNDO_DIR / f"{timestamp}.csv"

    shutil.copy2(DATA_FILE, undo_snapshot)

    # Restore next version
    next_snapshot = snapshots[-1]

    shutil.copy2(next_snapshot, DATA_FILE)

    next_snapshot.unlink()

    return pd.read_csv(DATA_FILE)
# =========================================
# RESET DATAFRAME OPERATION
# =========================================
def reset_dataframe():
    if not ORIGINAL_FILE.exists():
        raise FileNotFoundError("Original dataset not found.")

    # Load the untouched uploaded dataset
    original_df = pd.read_csv(ORIGINAL_FILE)

    # Save current state to undo history, then restore original
    save_dataframe(original_df)

    return {
        "status": "success",
        "message": "DataFrame restored to its original uploaded state.",
        "shape": original_df.shape
    }


# =========================================
# DATASET PROFILING
# =========================================

def profile_dataframe():

    df = load_dataframe()

    total_rows, total_columns = df.shape

    # Data type distribution
    dtype_summary = (
        df.dtypes.astype(str)
        .value_counts()
        .to_dict()
    )

    # Column-level missing value statistics
    missing_count = df.isna().sum()

    missing_summary = pd.DataFrame({
        "column_name": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_count": missing_count.values,
        "missing_percentage": (
            missing_count.values / total_rows * 100
            if total_rows > 0
            else 0
        )
    })

    # Keep only columns containing missing values
    missing_summary = (
        missing_summary[
            missing_summary["missing_count"] > 0
        ]
        .sort_values(
            by="missing_percentage",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # Identify completely empty columns
    fully_missing = missing_summary[
        missing_summary["missing_count"] == total_rows
    ]

    total_missing = int(missing_count.sum())

    total_cells = total_rows * total_columns

    missing_percentage = (
        round(total_missing / total_cells * 100, 2)
        if total_cells > 0
        else 0
    )

    # Identify numeric columns with missing values
    numeric_missing = missing_summary[
        missing_summary["data_type"].isin(
            ["int64", "int32", "float64", "float32"]
        )
    ]

    # Identify non-numeric columns with missing values
    non_numeric_missing = missing_summary[
        ~missing_summary["data_type"].isin(
            ["int64", "int32", "float64", "float32"]
        )
    ]

    return {
        "dimensions": {
            "rows": total_rows,
            "columns": total_columns
        },
        "data_types": dtype_summary,
        "missing_values": {
            "total": total_missing,
            "percentage": missing_percentage,
            "columns_with_missing_values": len(missing_summary),
            "fully_missing_columns": len(fully_missing),
            "numeric_columns_with_missing_values": len(numeric_missing),
            "non_numeric_columns_with_missing_values": len(non_numeric_missing)
        },
        "column_missing_summary": missing_summary.to_dict(
            orient="records"
        ),
        "numeric_missing_columns": numeric_missing[
            "column_name"
        ].tolist(),
        "non_numeric_missing_columns": non_numeric_missing[
            "column_name"
        ].tolist(),
        "fully_missing_column_names": fully_missing[
            "column_name"
        ].tolist()
    }


# =========================================
# 1. INSPECT DATAFRAME
# =========================================

def inspect_dataframe(detail: bool = False):

    df = load_dataframe()

    if not detail:
        return {
            "shape": df.shape,
            "total_columns": len(df.columns),
            "first_10_columns": df.columns[:10].tolist(),
            "data_type_summary": (
                df.dtypes.astype(str).value_counts().to_dict()
            ),
            "total_missing_values": int(df.isna().sum().sum())
        }

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict()
    }




# =========================================
# 4. MISSING VALUE SUMMARY
# =========================================

def missing_value_summary(top_n: int = 20):

    df = load_dataframe()

    missing = (
        df.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .head(top_n)
    )

    result = missing.reset_index()
    result.columns = ["protein", "missing_percentage"]

    return {
        "total_columns": len(df.columns),
        "results": result.to_dict(orient="records")
    }

# =========================================
# NUMERIC VALUE IMPUTATION
# =========================================

def impute_numeric_columns(strategy: str = "mean"):

    df = load_dataframe()

    strategy = strategy.lower()

    if strategy not in ["mean", "median", "mode"]:
        raise ValueError(
            "Strategy must be mean, median or mode."
        )

    # Identify numeric columns containing missing values
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    columns_to_impute = [
        col for col in numeric_columns
        if df[col].isna().any()
    ]

    imputed_columns = []
    skipped_columns = []
    total_filled = 0

    for column in columns_to_impute:

        missing_count = int(df[column].isna().sum())

        # Skip columns that are completely empty
        if df[column].isna().all():

            skipped_columns.append(column)
            continue

        # Calculate imputation value
        if strategy == "mean":
            fill_value = df[column].mean()

        elif strategy == "median":
            fill_value = df[column].median()

        else:
            fill_value = df[column].mode().iloc[0]

        # Fill missing values
        df[column] = df[column].fillna(fill_value)

        imputed_columns.append(column)
        total_filled += missing_count

    # Save updated working DataFrame
    save_dataframe(df)

    return {
        "strategy": strategy,
        "columns_imputed": len(imputed_columns),
        "columns_skipped": len(skipped_columns),
        "total_values_filled": total_filled,
        "imputed_column_names": imputed_columns,
        "skipped_column_names": skipped_columns
    }

# =========================================
# DESCRIBE A COLUMN
# =========================================


def describe_columns(columns: list):

    df = load_dataframe()

    results = []

    for column in columns:

        # Check whether the column exists
        if column not in df.columns:
            results.append({
                "column": column,
                "status": "error",
                "message": "Column not found."
            })
            continue

        data = df[column]

        missing_count = int(data.isna().sum())
        total_count = len(data)
        unique_count = int(data.nunique())

        # Check whether the column is numeric
        if pd.api.types.is_numeric_dtype(data) and unique_count > 20:

            # Continuous column
            if missing_count > 0:

                results.append({
                    "column": column,
                    "type": "continuous",
                    "status": "missing_values_found",
                    "total_count": total_count,
                    "missing_values": missing_count,
                    "message": (
                        "Please impute or drop missing values "
                        "before describing this column."
                    )
                })

            else:

                results.append({
                    "column": column,
                    "type": "continuous",
                    "status": "success",
                    "count": int(data.count()),
                    "unique_values": unique_count,
                    "mean": float(data.mean()),
                    "median": float(data.median()),
                    "std": float(data.std()),
                    "min": float(data.min()),
                    "max": float(data.max()),
                    "25_percentile": float(data.quantile(0.25)),
                    "50_percentile": float(data.quantile(0.50)),
                    "75_percentile": float(data.quantile(0.75))
                })

        else:

            # Categorical column
            category_counts = data.value_counts(dropna=False)

            counts = []

            for category, count in category_counts.items():

                if pd.isna(category):
                    category = "Missing values"

                percentage = (count / total_count) * 100 if total_count > 0 else 0

                counts.append({
                    "category": str(category),
                    "count": int(count),
                    "percentage": round(percentage, 2)
                })

            results.append({
                "column": column,
                "type": "categorical",
                "status": "success",
                "total_count": total_count,
                "missing_values": missing_count,
                "unique_categories": len(category_counts),
                "category_counts": counts
            })

    return {
        "status": "completed",
        "columns_described": len(results),
        "results": results
    }
