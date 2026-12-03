
from mcp.server.fastmcp import FastMCP

from df_gen_ai.tools.dataframe_tools import (
    inspect_dataframe as inspect_df,
    missing_value_summary,
    describe_columns,
    select_columns as select_df_columns,
    filter_rows as filter_df_rows,
    remove_columns as remove_df_columns,
)
from df_gen_ai.tools.visualization_tools import (
    scatter_plot as generate_scatter_plot,
    continuous_vs_categorical_plot as generate_continuous_vs_categorical_plot,
    spearman_analysis as calculate_spearman_analysis,
)

from typing import Literal
import sys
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

# =========================================
# SELECT DATAFRAME COLUMNS
# =========================================

@server.tool()
def select_columns(
    selection_mode: Literal[
    "names",
    "positions",
    "position_range",
    "name_range",
    "first_n",
    "last_n",
    ]| None = None,
    columns: list[str | int] | None = None,
    start: str | int | None = None,
    end: str | int | None = None,
    n: int | None = None,
) -> dict:
    """
    Select columns from the current working DataFrame.

    SUPPORTED SELECTION MODES:

    1. names:
       Select columns using their exact names.
       Example: columns=["time", "age"]

    2. positions:
       Select specific columns using 1-based positions.
       Example: columns=[1, 3, 5]

    3. position_range:
       Select an inclusive range using 1-based positions.
       Example: start=2, end=6

    4. name_range:
       Select an inclusive range between two column names.
       Example: start="time", end="wtkg"

    5. first_n:
       Select the first N columns.
       Example: n=5

    6. last_n:
       Select the last N columns.
       Example: n=5

    IMPORTANT:
    - Always identify the correct selection_mode.
    - Use exact column names when selecting by names.
    - Positional indexes are 1-based and inclusive.
    - Do not invent column names or positions.
    - Supply only the arguments required by the selected mode.
    - Do not ask the user to choose a mode when their
      request clearly identifies the selection operation.
    IMPORTANT:
    - Always identify the correct selection_mode.
    - Use exact column names when selecting by names.
    - Positional indexes are 1-based and inclusive.
    - Do not invent column names or positions.
    - Supply only the arguments required by the selected mode.
    - Do not ask the user to choose a mode when their
    request clearly identifies the selection operation.
    The selected columns replace the current working DataFrame.
    The original uploaded DataFrame remains unchanged.
    """
    # Infer selection mode when omitted by the LLM
    if selection_mode is None:

        if columns is not None:
            if not columns:
                raise ValueError(
                    "At least one column must be provided."
                )
            if all(isinstance(col, str) for col in columns):
                selection_mode = "names"

            elif all(
                isinstance(col, int) and not isinstance(col, bool)
                for col in columns
            ):
                selection_mode = "positions"

            else:
                raise ValueError(
                    "Cannot infer selection mode from mixed column types."
                )

        elif start is not None and end is not None:

            if (
                isinstance(start, int)
                and not isinstance(start, bool)
                and isinstance(end, int)
                and not isinstance(end, bool)
            ):
                selection_mode = "position_range"

            elif isinstance(start, str) and isinstance(end, str):
                selection_mode = "name_range"

            else:
                raise ValueError(
                    "Start and end must have matching types."
                )

        else:
            raise ValueError(
                "selection_mode is required for first_n and last_n."
            )
    print(
    "SELECT_COLUMNS MCP ARGUMENTS:",
    {
        "selection_mode": selection_mode,
        "columns": columns,
        "start": start,
        "end": end,
        "n": n,
    },
    file=sys.stderr,
    flush=True
)
    return select_df_columns(
        selection_mode=selection_mode,
        columns=columns,
        start=start,
        end=end,
        n=n,
    )

# =========================================
# SELECT COLUMN RANGE
# =========================================

@server.tool()
def select_column_range(
    start: str | int | None = None,
    end: str | int | None = None,
    selection_mode: Literal[
        "name_range",
        "first_n",
        "last_n"
    ] | None = None,
    n: int | None = None,
) -> dict:
    """
    Select a range of columns or the first/last N columns.

    For first_n and last_n, provide n.
    For name_range, provide start and end column names.
    """

    # Handle first N / last N selection
    if selection_mode in ("first_n", "last_n"):

        if n is None or n <= 0:
            raise ValueError(
                "A positive n value is required."
            )

        return select_df_columns(
            selection_mode=selection_mode,
            n=n,
        )

    # Handle inclusive column-name range
    if start is None or end is None:
        raise ValueError(
            "Both start and end column names are required."
        )

    if not isinstance(start, str) or not isinstance(end, str):
        raise ValueError(
            "Column range boundaries must be column names."
        )

    return select_df_columns(
        selection_mode="name_range",
        start=start,
        end=end,
    )
# =========================================
# REMOVE DATAFRAME COLUMNS
# =========================================

@server.tool()
def remove_columns(
    removal_mode: Literal[
        "names",
        "positions"
    ],
    columns: list[str | int],
) -> dict:
    """
    Remove specific columns from the current working DataFrame.

    SUPPORTED REMOVAL MODES:

    1. names:
       Remove columns using exact column names.
       Example: columns=["age", "gender"]

    2. positions:
       Remove columns using 1-based positions.
       Example: columns=[2, 4]

    IMPORTANT:
    - Use exact column names.
    - Positions are 1-based.
    - Multiple columns can be removed in one call.
    - At least one column must remain.
    - The original uploaded DataFrame remains unchanged.
    """

    return remove_df_columns(
        removal_mode=removal_mode,
        columns=columns,
    )

# =========================================
# FILTER DATAFRAME ROWS
# =========================================

@server.tool()
def filter_rows(
    condition: dict | list[dict] | None = None,
    condition2: dict | None = None,
    logic: str | None = None,
    conditions: list[dict] | None = None,
    column: str | None = None,
    operator: str | None = None,
    value: str | int | float | bool | list | None = None,
    values: list | None = None,
    lower: int | float | None = None,
    upper: int | float | None = None,
    column2: str | None = None,
    operator2: str | None = None,
    value2: str | int | float | bool | list | None = None,
) -> dict:
    """
    Filter rows from the current working DataFrame.

    Accepts both nested condition structures and flat arguments.

    Nested example:
    condition={
        "column": "age",
        "operator": ">=",
        "value": 30
    }

    Flat example:
    column="age",
    operator=">=",
    value=30

    Supports nested AND, OR and NOT conditions.
    """

    # -------------------------------------
    # 1. Use an existing condition
    # -------------------------------------

    if condition is not None:

        # Combine separately supplied conditions
        additional_conditions = []

        if conditions is not None:
            additional_conditions.extend(conditions)

        if condition2 is not None:
            additional_conditions.append(condition2)

        if additional_conditions:
            condition = {
                "logic": logic.upper().strip() if logic else "AND",
                "conditions": [
                    condition,
                    *additional_conditions
                ]
            }

        # Handle multiple conditions supplied as a list
        if isinstance(condition, list):

            # Convert shorthand logical operators
            if logic is not None:
                group_logic = logic.upper().strip()

            elif operator in {"&", "AND", "and"}:
                group_logic = "AND"

            elif operator in {"|", "OR", "or"}:
                group_logic = "OR"

            else:
                raise ValueError(
                    "Multiple conditions require AND or OR."
                )

            if group_logic not in {"AND", "OR"}:
                raise ValueError(
                    "Multiple conditions support AND or OR."
                )

            condition = {
                "logic": group_logic,
                "conditions": condition
            }

        # Handle a single nested condition
        elif logic is not None:

            logic = logic.upper().strip()

            if logic == "NOT":
                condition = {
                    "logic": "NOT",
                    "condition": condition
                }

            elif logic in {"AND", "OR"}:
                condition = {
                    "logic": logic,
                    "conditions": conditions
                }

            else:
                raise ValueError(
                    "Logical operator must be AND, OR or NOT."
                )

    # -------------------------------------
    # 2. Construct a logical group
    # -------------------------------------

    elif logic is not None:

        logic = logic.upper().strip()

        if logic in {"AND", "OR"}:
            condition = {
                "logic": logic,
                "conditions": conditions
            }

        elif logic == "NOT":
            raise ValueError(
                "NOT requires a nested condition."
            )

        else:
            raise ValueError(
                "Logical operator must be AND, OR or NOT."
            )

    # -------------------------------------
    # 3. Construct flat or paired conditions
    # -------------------------------------

    elif column is not None:

        first_condition = {
            "column": column,
            "operator": operator,
        }

        if operator in {"in", "not_in", "not in"}:
            first_condition["values"] = (
                values if values is not None
                else value if isinstance(value, list)
                else None
            )

        elif operator in {
            "between", "not_between", "not between"
        }:
            first_condition["lower"] = lower
            first_condition["upper"] = upper

        elif operator not in {
            "is null", "is missing",
            "is not null", "is not missing",
            "is present", "is not present"
        }:
            first_condition["value"] = value

        # Handle a second condition
        if operator2 is not None:

            second_condition = {
                "column": column2 or column,
                "operator": operator2,
                "value": value2
            }

            condition = {
                "logic": logic.upper().strip() if logic else "AND",
                "conditions": [
                    first_condition,
                    second_condition
                ]
            }

        elif column2 is not None:
            raise ValueError(
                "A second column requires a second operator."
            )

        else:
            condition = first_condition
    # -------------------------------------
    # 3A. Normalize equality operators
    # -------------------------------------

    def normalize_condition(node):
        if not isinstance(node, dict):
            return

        if node.get("operator") == "==":
            node["operator"] = "="

        if "condition" in node:
            normalize_condition(node["condition"])

        if "conditions" in node:
            for child in node["conditions"]:
                normalize_condition(child)

    normalize_condition(condition)

    # -------------------------------------
    # 4. Execute the filtering operation
    # -------------------------------------

    return filter_df_rows(condition)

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
