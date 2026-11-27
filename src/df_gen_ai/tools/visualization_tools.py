import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import linregress, spearmanr

from df_gen_ai.tools.dataframe_tools import load_dataframe

# =========================================
# COLUMN CLASSIFICATION
# =========================================

def classify_column(df: pd.DataFrame, column: str) -> str:

    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")

    unique_values = df[column].nunique()

    if unique_values > 20:
        return "continuous"

    return "categorical"


# =========================================
# SCATTER PLOT
# =========================================

def scatter_plot(x_column: str, y_column: str):

    df = load_dataframe()

    # Validate columns
    if x_column not in df.columns:
        raise ValueError(f"Column not found: {x_column}")

    if y_column not in df.columns:
        raise ValueError(f"Column not found: {y_column}")

    # Classify columns
    x_type = classify_column(df, x_column)
    y_type = classify_column(df, y_column)

    # Check whether scatter plot is appropriate
    if x_type != "continuous" or y_type != "continuous":
        return {
            "status": "unsupported",
            "message": (
                "Scatter plot with linear regression requires "
                "both selected columns to be continuous."
            ),
            "x_column": x_column,
            "y_column": y_column,
            "x_type": x_type,
            "y_type": y_type
        }

    # =====================================
    # HANDLE MISSING AND INVALID VALUES
    # =====================================

    original_rows = len(df)

    plot_df = df[[x_column, y_column]].copy()

    # Count original missing values
    missing_x = int(plot_df[x_column].isna().sum())
    missing_y = int(plot_df[y_column].isna().sum())

    # Convert selected columns to numeric
    plot_df[x_column] = pd.to_numeric(
        plot_df[x_column], errors="coerce"
    )

    plot_df[y_column] = pd.to_numeric(
        plot_df[y_column], errors="coerce"
    )

    # Identify valid observations
    valid_mask = plot_df.notna().all(axis=1)

    excluded_rows = int((~valid_mask).sum())

    plot_df = plot_df.loc[valid_mask].copy()

    retained_rows = len(plot_df)

    if retained_rows < 3:
        return {
            "status": "error",
            "message": (
                f"Insufficient observations after removing missing "
                f"and invalid values. Only {retained_rows} rows remain."
            ),
            "original_rows": original_rows,
            "retained_rows": retained_rows,
            "excluded_rows": excluded_rows
        }

    if plot_df[x_column].nunique() < 2:
        return {
            "status": "error",
            "message": "X column must contain at least two unique values."
        }

    if plot_df[y_column].nunique() < 2:
        return {
            "status": "error",
            "message": "Y column must contain at least two unique values."
        }

    # =====================================
    # LINEAR REGRESSION
    # =====================================

    regression = linregress(
        plot_df[x_column],
        plot_df[y_column]
    )

    # =====================================
    # GENERATE SCATTER PLOT
    # =====================================

    fig, ax = plt.subplots(figsize=(5,3))

    sns.regplot(
        data=plot_df,
        x=x_column,
        y=y_column,
        ci=95,
        scatter_kws={"alpha": 0.6},
        line_kws={"color": "red"},
        ax=ax
    )

    ax.set_title(f"{y_column} vs {x_column}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)

    ax.text(
        0.05,
        0.95,
        (
            f"y = {regression.slope:.4f}x "
            f"+ {regression.intercept:.4f}\n"
            f"R² = {regression.rvalue ** 2:.4f}\n"
            f"p-value = {regression.pvalue:.4g}"
        ),
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.8
        }
    )

    fig.tight_layout()

    # =====================================
    # RETURN RESULTS
    # =====================================

    return {
        "status": "success",
        "plot": fig,
        "x_column": x_column,
        "y_column": y_column,
        "original_rows": original_rows,
        "missing_x": missing_x,
        "missing_y": missing_y,
        "excluded_rows": excluded_rows,
        "retained_rows": retained_rows,
        "observations": retained_rows,
        "slope": regression.slope,
        "intercept": regression.intercept,
        "r_squared": regression.rvalue ** 2,
        "p_value": regression.pvalue,
        "standard_error": regression.stderr
    }


# =========================================
# CONTINUOUS VS CATEGORICAL PLOT
# =========================================

def continuous_vs_categorical_plot(
    continuous_column: str,
    categorical_column: str,
):
    df = load_dataframe()

    if continuous_column not in df.columns:
        raise ValueError(f"Column not found: {continuous_column}")

    if categorical_column not in df.columns:
        raise ValueError(f"Column not found: {categorical_column}")

    if continuous_column == categorical_column:
        raise ValueError("Choose two different columns.")

    continuous_type = classify_column(df, continuous_column)
    categorical_type = classify_column(df, categorical_column)

    if continuous_type != "continuous":
        return {
            "status": "unsupported",
            "message": (
                f"{continuous_column} is not classified as continuous."
            ),
        }

    if categorical_type != "categorical":
        return {
            "status": "unsupported",
            "message": (
                f"{categorical_column} is not classified as categorical."
            ),
        }

    original_rows = len(df)
    plot_df = df[[continuous_column, categorical_column]].copy()

    plot_df[continuous_column] = pd.to_numeric(
        plot_df[continuous_column],
        errors="coerce",
    )

    valid_mask = plot_df[continuous_column].notna() & plot_df[
        categorical_column
    ].notna()

    plot_df = plot_df.loc[valid_mask].copy()
    excluded_rows = original_rows - len(plot_df)

    if plot_df.empty:
        return {
            "status": "error",
            "message": "No valid rows are available to plot.",
            "original_rows": original_rows,
            "excluded_rows": excluded_rows,
        }

    category_order = plot_df[categorical_column].drop_duplicates().tolist()

    fig, ax = plt.subplots(
        figsize=(max(6, len(category_order) * 0.7), 4.5)
    )

    sns.boxplot(
        data=plot_df,
        x=categorical_column,
        y=continuous_column,
        order=category_order,
        showfliers=False,
        ax=ax,
    )

    ax.set_title(f"{continuous_column} by {categorical_column}")
    ax.set_xlabel(categorical_column)
    ax.set_ylabel(continuous_column)
    ax.tick_params(axis="x", rotation=30)

    fig.subplots_adjust(bottom=0.24)
    fig.text(
        0.5,
        0.03,
        (
            f"Observations: {len(plot_df):,}    "
            f"Categories: {len(category_order):,}    "
            f"Rows excluded: {excluded_rows:,}"
        ),
        ha="center",
        va="bottom",
        fontsize=9,
    )

    return {
        "status": "success",
        "plot": fig,
        "plot_type": "continuous_vs_categorical",
        "continuous_column": continuous_column,
        "categorical_column": categorical_column,
        "observations": len(plot_df),
        "category_count": len(category_order),
        "original_rows": original_rows,
        "excluded_rows": excluded_rows,
        "categories": category_order,
    }

# ========================================
# SPEARMAN CORRELATION
# ========================================
def spearman_analysis(x_column: str, y_column: str | None = None) -> dict:
    """Calculate Spearman correlation for a column pair or against all continuous columns."""
    df = load_dataframe()

    if x_column not in df.columns:
        raise ValueError(f"Column not found: {x_column}")

    def numeric_continuous(column: str) -> bool:
        return (
            pd.api.types.is_numeric_dtype(df[column])
            and classify_column(df, column) == "continuous"
        )

    if not numeric_continuous(x_column):
        return {
            "status": "unsupported",
            "message": f"{x_column} is not classified as a numeric continuous column.",
        }

    def valid_pair(column: str) -> pd.DataFrame:
        pair = df[[x_column, column]].apply(pd.to_numeric, errors="coerce")
        return pair.dropna()

    if y_column is not None:
        if y_column not in df.columns:
            raise ValueError(f"Column not found: {y_column}")
        if y_column == x_column:
            raise ValueError("Choose two different columns.")
        if not numeric_continuous(y_column):
            return {
                "status": "unsupported",
                "message": f"{y_column} is not classified as a numeric continuous column.",
            }

        pair = valid_pair(y_column)
        if len(pair) < 3:
            return {
                "status": "error",
                "message": "At least 3 complete rows are required.",
            }

        rho, p_value = spearmanr(pair[x_column], pair[y_column])
        if pd.isna(rho) or pd.isna(p_value):
            return {
                "status": "error",
                "message": "Spearman correlation could not be calculated; check for constant values.",
            }
        linear_fit = linregress(pair[x_column], pair[y_column])

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.regplot(data=pair, x=x_column, y=y_column, ci=95, scatter_kws={"alpha": 0.6}, line_kws={"color": "red"}, ax=ax)        
        #ax.text(0.05, 0.95, f"y = {linear_fit.slope:.4f}x + {linear_fit.intercept:.4f}", transform=ax.transAxes, va="top", bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8})
        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)
        ax.set_title(f"Spearman correlation: {x_column} vs {y_column}")

        stats_text = (
            f"Observations: {len(pair):,}    "
            f"Spearman's ρ: {rho:.4f}    "
            f"P-value: {p_value:.3e}\n"
            f"Linear-fit intercept: {linear_fit.intercept:.4f}"
        )

        fig.subplots_adjust(bottom=0.30)
        fig.text(
            0.5,
            0.02,
            stats_text,
            ha="center",
            va="bottom",
            fontsize=10,
        )

        return {
            "status": "success",
            "analysis_type": "pair",
            "x_column": x_column,
            "y_column": y_column,
            "observations": len(pair),
            "excluded_rows": len(df) - len(pair),
            "spearman_rho": float(rho),
            "p_value": float(p_value),
            "linear_fit_intercept": float(linear_fit.intercept),
            "plot": fig,
        }

    comparison_columns = [
        column
        for column in df.columns
        if column != x_column and numeric_continuous(column)
    ]

    if not comparison_columns:
        return {
            "status": "error",
            "message": "No other numeric continuous columns are available.",
        }

    results = []
    for column in comparison_columns:
        pair = valid_pair(column)
        if len(pair) < 3:
            continue

        rho, p_value = spearmanr(pair[x_column], pair[column])
        if pd.isna(rho) or pd.isna(p_value):
            continue

        results.append({
            "column": column,
            "observations": len(pair),
            "spearman_rho": float(rho),
            "p_value": float(p_value),
            "correlation": (
                "positive" if rho > 0
                else "negative" if rho < 0
                else "no correlation"
            ),
        })

    if not results:
        return {
            "status": "error",
            "message": "No valid column pairs had enough usable data.",
        }

    # Benjamini–Hochberg false discovery rate adjustment.
    order = sorted(range(len(results)), key=lambda i: results[i]["p_value"])
    total = len(order)
    adjusted = [1.0] * total
    running_min = 1.0

    for rank_index in range(total - 1, -1, -1):
        result_index = order[rank_index]
        rank = rank_index + 1
        running_min = min(
            running_min,
            results[result_index]["p_value"] * total / rank,
        )
        adjusted[result_index] = min(running_min, 1.0)

    for index, result in enumerate(results):
        result["fdr_adjusted_p_value"] = adjusted[index]

    results_df = pd.DataFrame(results)

    return {
        "status": "success",
        "analysis_type": "against_all",
        "source_column": x_column,
        "results": results_df.to_dict(orient="records"),
        "csv": results_df.to_csv(index=False),
    }