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

def initialize_dataset(df):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save untouched original dataset
    df.to_csv(ORIGINAL_FILE, index=False)

    # Create initial working copy
    df.to_csv(DATA_FILE, index=False)

def load_dataframe():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "No dataset loaded. Please upload a CSV file first."
        )

    return pd.read_csv(DATA_FILE)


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


# =========================================
# SELECT DATAFRAME COLUMNS
# =========================================

def select_columns(
    selection_mode: str,
    columns: list | None = None,
    start: str | int | None = None,
    end: str | int | None = None,
    n: int | None = None
):
    df = load_dataframe()

    selection_mode = selection_mode.lower().strip()

    if not df.columns.is_unique:
        raise ValueError(
            "Column selection requires unique column names. "
            "The current DataFrame contains duplicate column names."
        )

    total_columns = len(df.columns)
    selected_positions = []

    # -------------------------------------
    # 1. Select by column names
    # -------------------------------------

    if selection_mode == "names":

        if not columns:
            raise ValueError("Provide at least one column name.")

        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column names were provided.")

        missing_columns = [
            col for col in columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        selected_positions = [
            df.columns.get_loc(col)
            for col in columns
        ]

    # -------------------------------------
    # 2. Select by column positions
    # -------------------------------------

    elif selection_mode == "positions":

        if not columns:
            raise ValueError("Provide at least one column position.")

        if any(
            isinstance(pos, bool) or not isinstance(pos, int)
            for pos in columns
        ):
            raise ValueError("Column positions must be integers.")

        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column positions were provided.")

        if any(pos < 1 or pos > total_columns for pos in columns):
            raise ValueError(
                f"Column positions must be between 1 and {total_columns}."
            )

        # Convert 1-based positions to 0-based indexes
        selected_positions = [
            pos - 1 for pos in columns
        ]

    # -------------------------------------
    # 3. Select an inclusive position range
    # -------------------------------------

    elif selection_mode == "position_range":

        if (
            isinstance(start, bool) or
            isinstance(end, bool) or
            not isinstance(start, int) or
            not isinstance(end, int)
        ):
            raise ValueError("Start and end must be integer positions.")

        if start < 1 or end > total_columns or start > end:
            raise ValueError(
                f"Provide a valid inclusive range between 1 and {total_columns}."
            )

        selected_positions = list(
            range(start - 1, end)
        )

    # -------------------------------------
    # 4. Select an inclusive column-name range
    # -------------------------------------

    elif selection_mode == "name_range":

        if not isinstance(start, str) or not isinstance(end, str):
            raise ValueError(
                "Start and end must be column names."
            )

        if start not in df.columns:
            raise ValueError(f"Start column not found: {start}")

        if end not in df.columns:
            raise ValueError(f"End column not found: {end}")

        start_position = df.columns.get_loc(start)
        end_position = df.columns.get_loc(end)

        if start_position > end_position:
            raise ValueError(
                "Start column must appear before end column."
            )

        selected_positions = list(
            range(start_position, end_position + 1)
        )

    # -------------------------------------
    # 5. Select first N columns
    # -------------------------------------

    elif selection_mode == "first_n":

        if (
            isinstance(n, bool) or
            not isinstance(n, int) or
            n < 1 or
            n > total_columns
        ):
            raise ValueError(
                f"N must be between 1 and {total_columns}."
            )

        selected_positions = list(range(n))

    # -------------------------------------
    # 6. Select last N columns
    # -------------------------------------

    elif selection_mode == "last_n":

        if (
            isinstance(n, bool) or
            not isinstance(n, int) or
            n < 1 or
            n > total_columns
        ):
            raise ValueError(
                f"N must be between 1 and {total_columns}."
            )

        selected_positions = list(
            range(total_columns - n, total_columns)
        )

    else:
        raise ValueError(
            "Invalid selection mode. Choose names, positions, "
            "position_range, name_range, first_n or last_n."
        )

    # -------------------------------------
    # Apply selection and save
    # -------------------------------------

    selected_df = df.iloc[:, selected_positions].copy()

    # Save only after successful validation
    save_dataframe(selected_df)

    selected_columns = selected_df.columns.tolist()

    return {
        "status": "success",
        "selection_mode": selection_mode,
        "selected_columns": selected_columns,
        "selected_positions": [
            pos + 1 for pos in selected_positions
        ],
        "total_columns_selected": len(selected_columns),
        "shape": selected_df.shape,
        "message": (
            f"Successfully selected {len(selected_columns)} columns."
        )
    }




# =========================================
# FILTER DATAFRAME ROWS
# =========================================

def filter_rows(condition: dict):

    df = load_dataframe()

    if not isinstance(condition, dict) or not condition:
        raise ValueError("Provide a valid filter condition.")

    if not df.columns.is_unique:
        raise ValueError(
            "Row filtering requires unique column names. "
            "The current DataFrame contains duplicate column names."
        )

    valid_operators = {
        "=", "!=", ">", "<", ">=", "<=",
        "in", "not_in", "not in",
        "between", "not_between", "not between",
        "is null", "is missing",
        "is not null", "is not missing",
        "is present", "is not present"
    }
    # -------------------------------------
    # Evaluate individual conditions
    # -------------------------------------

    def evaluate_condition(node):

        if not isinstance(node, dict):
            raise ValueError("Each condition must be a dictionary.")

        # ---------------------------------
        # Logical AND / OR
        # ---------------------------------

        if "logic" in node:

            logic = node["logic"].upper().strip()

            if logic in {"AND", "OR"}:

                conditions = node.get("conditions")

                if not isinstance(conditions, list) or not conditions:
                    raise ValueError(
                        f"{logic} requires a non-empty conditions list."
                    )

                masks = [
                    evaluate_condition(item)
                    for item in conditions
                ]

                result = masks[0]

                for mask in masks[1:]:

                    if logic == "AND":
                        result = result & mask

                    else:
                        result = result | mask

                return result

            # ---------------------------------
            # Logical NOT
            # ---------------------------------

            elif logic == "NOT":

                nested_condition = node.get("condition")

                if not isinstance(nested_condition, dict):
                    raise ValueError(
                        "NOT requires a nested condition."
                    )

                return ~evaluate_condition(nested_condition)

            else:
                raise ValueError(
                    "Invalid logical operator. Use AND, OR or NOT."
                )

        # ---------------------------------
        # Individual column condition
        # ---------------------------------

        column = node.get("column")
        operator = node.get("operator")

        if not isinstance(column, str) or not column:
            raise ValueError("Every condition must specify a column.")

        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

        if not isinstance(operator, str):
            raise ValueError("Every condition must specify an operator.")

        operator = operator.lower().strip()

        if operator not in valid_operators:
            raise ValueError(
                f"Invalid operator: {operator}. "
                f"Supported operators: {sorted(valid_operators)}."
            )

        series = df[column]

        # ---------------------------------
        # Missing / present value operators
        # ---------------------------------

        if operator in {"is null", "is missing", "is not present"}:
            mask = series.isna()

        elif operator in {
            "is not null", "is not missing", "is present"
        }:
            mask = series.notna()
        

        # ---------------------------------
        # Membership operators
        # ---------------------------------

        elif operator in {"in", "not_in", "not in"}:

            values = node.get("values")

            if not isinstance(values, list) or not values:
                raise ValueError(
                    f"Operator '{operator}' requires a non-empty values list."
                )

            mask = series.isin(values)
            if operator in {"not_in", "not in"}:
                mask = ~mask

        # ---------------------------------
        # Range operators
        # ---------------------------------

        elif operator in {"between", "not_between", "not between"}:

            lower = node.get("lower")
            upper = node.get("upper")

            if (
                isinstance(lower, bool) or
                isinstance(upper, bool) or
                not isinstance(lower, (int, float)) or
                not isinstance(upper, (int, float))
            ):
                raise ValueError(
                    f"Numeric lower and upper boundaries are required "
                    f"for column '{column}'."
                )

            if lower > upper:
                raise ValueError(
                    f"Lower boundary cannot exceed upper boundary "
                    f"for column '{column}'."
                )

            if not pd.api.types.is_numeric_dtype(series):
                raise ValueError(
                    f"Column '{column}' must be numeric for range filtering."
                )

            if operator == "between":
                mask = series.ge(lower) & series.le(upper)

            else:
                mask = series.lt(lower) | series.gt(upper)

        # ---------------------------------
        # Comparison operators
        # ---------------------------------

        else:

            if "value" not in node:
                raise ValueError(
                    f"Operator '{operator}' requires a value."
                )

            value = node["value"]

            if operator in {">", "<", ">=", "<="}:

                if (
                    isinstance(value, bool) or
                    not isinstance(value, (int, float))
                ):
                    raise ValueError(
                        f"Operator '{operator}' requires a numeric value."
                    )

                if not pd.api.types.is_numeric_dtype(series):
                    raise ValueError(
                        f"Column '{column}' must be numeric "
                        f"for operator '{operator}'."
                    )

            try:

                if operator == "=":
                    mask = series.eq(value)

                elif operator == "!=":
                    mask = series.ne(value)

                elif operator == ">":
                    mask = series.gt(value)

                elif operator == "<":
                    mask = series.lt(value)

                elif operator == ">=":
                    mask = series.ge(value)

                elif operator == "<=":
                    mask = series.le(value)

            except (TypeError, ValueError):
                raise ValueError(
                    f"Value '{value}' is incompatible with column '{column}'."
                )

        return mask.fillna(False).astype(bool)

    # -------------------------------------
    # Evaluate complete condition tree
    # -------------------------------------

    combined_mask = evaluate_condition(condition)

    # -------------------------------------
    # Apply filtering
    # -------------------------------------

    filtered_df = df.loc[combined_mask].copy()

    rows_before = len(df)
    rows_after = len(filtered_df)
    rows_removed = rows_before - rows_after

    # Save only after successful validation
    save_dataframe(filtered_df)

    return {
        "status": "success",
        "condition": condition,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_removed,
        "shape": filtered_df.shape,
        "message": (
            f"Successfully filtered DataFrame. "
            f"{rows_after} rows retained and "
            f"{rows_removed} rows removed."
        )
    }

# =========================================
# REMOVE DATAFRAME COLUMNS
# =========================================

def remove_columns(
    removal_mode: str,
    columns: list | None = None
):
    df = load_dataframe()

    removal_mode = removal_mode.lower().strip()

    if not df.columns.is_unique:
        raise ValueError(
            "Column removal requires unique column names."
        )

    total_columns = len(df.columns)

    if not columns:
        raise ValueError("Provide at least one column to remove.")

    if removal_mode == "names":

        if not all(isinstance(col, str) for col in columns):
            raise ValueError("Column names must be strings.")

        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column names were provided.")

        missing_columns = [
            col for col in columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns not found: {missing_columns}"
            )

        removed_columns = columns.copy()

    elif removal_mode == "positions":

        if any(
            isinstance(pos, bool) or not isinstance(pos, int)
            for pos in columns
        ):
            raise ValueError(
                "Column positions must be integers."
            )

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Duplicate column positions were provided."
            )

        if any(
            pos < 1 or pos > total_columns
            for pos in columns
        ):
            raise ValueError(
                f"Column positions must be between 1 and {total_columns}."
            )

        removed_columns = [
            df.columns[pos - 1]
            for pos in columns
        ]

    else:
        raise ValueError(
            "Invalid removal mode. Choose names or positions."
        )

    if len(removed_columns) == total_columns:
        raise ValueError(
            "Cannot remove all columns. "
            "At least one column must remain."
        )

    remaining_df = df.drop(
        columns=removed_columns
    ).copy()

    save_dataframe(remaining_df)

    return {
        "status": "success",
        "removed_columns": removed_columns,
        "remaining_columns": remaining_df.columns.tolist(),
        "total_columns_removed": len(removed_columns),
        "shape": remaining_df.shape,
        "message": (
            f"Successfully removed {len(removed_columns)} columns."
        )
    }
