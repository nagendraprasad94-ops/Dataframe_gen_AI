
from mcp.server.fastmcp import FastMCP

from df_gen_ai.tools.dataframe_tools import (
    inspect_dataframe as inspect_df,
    missing_value_summary,
    describe_columns,
)
from df_gen_ai.tools.visualization_tools import (
    scatter_plot as generate_scatter_plot,
    continuous_vs_categorical_plot as generate_continuous_vs_categorical_plot,
    spearman_analysis as calculate_spearman_analysis,
)



# 1. Create MCP server
server = FastMCP("dataframe-agent")


# 2. Inspect DataFrame
@server.tool()
def inspect_dataframe(detail: bool = False) -> dict:
    """Inspect the loaded DataFrame.

    Set detail=False for a compact overview.
    Set detail=True for complete column metadata.
    """
    return inspect_df(detail)




@server.tool()
def get_missing_value_summary(top_n: int = 20) -> dict:
    """Calculate missing-value percentages for the top N columns."""
    return missing_value_summary(top_n)


@server.tool()
def describe_dataframe_column(columns: list[str]) -> dict:
    """
    Describe and summarize one or more columns from the
    currently loaded DataFrame.

    USER REQUEST INTERPRETATION:

    - Accept one column or multiple columns.
    - If the user asks to describe a specific column,
      describe that column.
    - If the user asks to describe multiple columns,
      analyze every requested column.
    - Use the exact column names provided by the user.
    - Never invent or assume column names.
    - If a requested column does not exist, report it clearly.

    COLUMN CLASSIFICATION:

    1. CONTINUOUS NUMERIC COLUMNS:

       - Identify the column as continuous numeric data.
       - Report the number of observations.
       - Report mean, median and standard deviation.
       - Report minimum and maximum values.
       - Report the 25th, 50th and 75th percentiles.
       - Report the number of unique values.

       IMPORTANT:
       If missing values are present in a continuous column,
       do not calculate descriptive statistics.
       Inform the user that they must first impute or remove
       the missing values before describing that column.

    2. CATEGORICAL COLUMNS:

       - Identify the column as categorical data.
       - Report the total number of observations.
       - Report the number of unique categories.
       - Report the count of every category.
       - Report the percentage of each category.
       - Include missing values as a separate category.
       - Do not discard missing values during category counting.

       Categorical columns can contain numeric or string values.

    MULTIPLE COLUMN ANALYSIS:

    When multiple columns are requested:

       - Analyze each column independently.
       - Return the description and statistics for every column.
       - Clearly distinguish continuous and categorical columns.
       - Identify columns containing missing values.
       - Provide a concise combined summary of the requested columns.
       - Do not skip a column because another column has missing values.
       - Do not assume relationships or correlations between columns
         unless the user explicitly requests such an analysis.

    RESPONSE EXPECTATIONS:

       - Return structured results for the LLM to interpret.
       - Preserve actual column names and numerical values.
       - Never fabricate statistics or category counts.
       - Do not generate Python or Pandas code.
       - The LLM should explain the results in clear,
         concise natural language.
       - When multiple columns are requested, organize the
         response column by column, followed by an overall summary.

    """
    return describe_columns(columns)

@server.tool()
def describe_entire_dataframe() -> dict:
    """Describe every column in the current working DataFrame."""
    from df_gen_ai.tools.dataframe_tools import load_dataframe

    df = load_dataframe()

    columns = df.columns.tolist()

    return describe_columns(columns)



# =========================================
# SCATTER PLOT TOOL
# =========================================

@server.tool()
def scatter_plot(x_column: str, y_column: str) -> dict:
    """Generate a scatter plot with linear regression."""

    import tempfile
    import matplotlib.pyplot as plt

    result = generate_scatter_plot(
        x_column=x_column,
        y_column=y_column
    )

    if result["status"] != "success":
        return result

    # Create a temporary PNG file
    with tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False
    ) as temp_file:

        plot_path = temp_file.name


    try:
        fig = result["plot"]
        fig.subplots_adjust(bottom=0.25)

        stats_text = (
            f"Observations: {result['observations']:,}    "
            f"R²: {result['r_squared']:.4f}    "
            f"P-value: {result['p_value']:.3e}\n"
            f"Slope: {result['slope']:.4f}    "
            f"Intercept: {result['intercept']:.4f}    "
            f"Standard Error: {result['standard_error']:.4f}"
        )

        fig.text(
            0.5,
            0.03,
            stats_text,
            ha="center",
            va="bottom",
            fontsize=9,
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "lightgray",
                "boxstyle": "round,pad=0.5",
            },
        )
        result["plot"].savefig(
            plot_path,
            format="png",
            dpi=120,
            bbox_inches="tight"
        )

    finally:
        plt.close(result["plot"])

    # Remove Matplotlib figure from tool response
    result.pop("plot")

    # Return temporary image location
    result["plot_path"] = plot_path

    return result

@server.tool()
def continuous_vs_categorical_plot(
    continuous_column: str,
    categorical_column: str,
) -> dict:
    """Generate a box plot of a continuous column grouped by category."""

    import tempfile
    import matplotlib.pyplot as plt

    result = generate_continuous_vs_categorical_plot(
        continuous_column=continuous_column,
        categorical_column=categorical_column,
    )

    if result["status"] != "success":
        return result

    with tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False,
    ) as temp_file:
        plot_path = temp_file.name

    try:
        result["plot"].savefig(
            plot_path,
            format="png",
            dpi=120,
            bbox_inches="tight",
        )
    finally:
        plt.close(result["plot"])

    result.pop("plot")
    result["plot_path"] = plot_path

    return result

@server.tool()
def spearman_correlation(
    x_column: str,
    y_column: str | None = None,
) -> dict:
    """
    Calculate Spearman correlation.

    If y_column is supplied, calculate the correlation between the
    two columns and return a scatter plot with the statistics.

    If y_column is omitted, compare x_column against all other
    numeric continuous columns and return the results as CSV data.
    """
    import tempfile
    import matplotlib.pyplot as plt

    result = calculate_spearman_analysis(
        x_column=x_column,
        y_column=y_column,
    )

    if result.get("status") != "success" or result.get("analysis_type") != "pair":
        return result

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
        plot_path = temp_file.name

    try:
        result["plot"].savefig(
            plot_path,
            format="png",
            dpi=120,
            bbox_inches="tight",
        )
    finally:
        plt.close(result["plot"])

    result.pop("plot")
    result["plot_path"] = plot_path
    return result
# 5. Start MCP server
if __name__ == "__main__":
    server.run(transport="stdio")
