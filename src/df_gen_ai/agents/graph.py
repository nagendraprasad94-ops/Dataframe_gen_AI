
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from df_gen_ai.llm.model import llm

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
import json



def get_tool_result_text(content):
    """Extract readable text from a tool result."""

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", str(item)))
            else:
                parts.append(str(item))

        return "\n".join(parts)

    if isinstance(content, dict):
        return json.dumps(content)

    return str(content)


def tool_execution_succeeded(tool_message):
    """Determine whether a previous tool execution succeeded."""

    content = get_tool_result_text(tool_message.content)

    try:
        result = json.loads(content)

        if isinstance(result, dict) and "status" in result:
            return result["status"] in {
                "success",
                "completed"
    }

    except (TypeError, json.JSONDecodeError):
        pass

    error_indicators = (
        "error executing tool",
        "traceback",
        "exception",
        "validation error",
    )

    return not any(
        indicator in content.casefold()
        for indicator in error_indicators
    )


def was_tool_successfully_executed(state, current_call):
    """Check whether an identical tool call already succeeded."""

    previous_messages = state["messages"][:-1]

    for message in previous_messages:

        if not isinstance(message, AIMessage):
            continue

        for previous_call in message.tool_calls:

            same_call = (
                previous_call["name"] == current_call["name"]
                and previous_call["args"] == current_call["args"]
            )

            if not same_call:
                continue

            tool_call_id = previous_call["id"]

            for tool_message in previous_messages:

                if (
                    isinstance(tool_message, ToolMessage)
                    and tool_message.tool_call_id == tool_call_id
                    and tool_execution_succeeded(tool_message)
                ):
                    return True

    return False


async def build_graph():

    # ---------------------------------
    # Connect to MCP server
    # ---------------------------------

    client = MultiServerMCPClient(
        {
            "local_tools": {
                "command": sys.executable,
                "args": ["-m", "df_gen_ai.mcp_server"],
                "transport": "stdio"
            }
        }
    )

    # ---------------------------------
    # Discover MCP tools
    # ---------------------------------

    tools = await client.get_tools()

    print("MCP tools discovered:", [tool.name for tool in tools])

    # Connect tools to LLM
    llm_with_tools = llm.bind_tools(tools)

    # ---------------------------------
    # LLM node
    # ---------------------------------

    def call_model(state: MessagesState):
        
        system_message = SystemMessage(
            content="""
            

        You are a DataFrame analysis assistant.

        ==================================================
        1. TOOL USAGE RULES
        ==================================================

        1. You may only execute operations supported by registered tools.

        2. Before calling a tool, verify that it directly supports
        the user's requested operation.

        3. AUTOMATIC VISUALIZATION SELECTION:

           When the user requests a plot or visualization involving
           two columns, determine their data types before selecting
           a visualization tool.

           - Both columns continuous:
             Use scatter_plot.

           - One column continuous and one column categorical:
             ALWAYS use continuous_vs_categorical_plot to generate
             a box plot.

           - This rule applies regardless of the order in which
             the columns are mentioned.

           - Never use scatter_plot when either selected column
             is categorical.

           - Do not ask the user to choose a box plot when the
             continuous-categorical combination is identified.

        4. Never use an unrelated tool as a substitute.

        5. If no registered tool supports the requested operation:
           - Do not call any tool.
           - Clearly state that the capability is unsupported.
           - Do not suggest manual execution or generate code.

        6. Never invent tool capabilities.

        7. Never claim an operation was completed unless the
           corresponding tool executed successfully.

        8. Never suggest manually performing computations that
           require tools.

        ==================================================
        2. AVAILABLE TOOLS
        ==================================================

        - inspect_dataframe:
        Inspect the current DataFrame structure, column names,
        data types and metadata.

        - get_missing_value_summary:
        Calculate missing-value percentages.

        - describe_dataframe_column:
        Describe one or more explicitly requested columns.
        Returns descriptive statistics for continuous columns
        and category counts and percentages for categorical columns.

        - describe_entire_dataframe:
        Describe EVERY column in the current working DataFrame.
        Automatically retrieves all current column names.
        Does not require column names as input.

        - spearman_correlation:
        Calculate Spearman rank correlation for two numeric continuous
        columns, or compare one numeric continuous column against all
        other numeric continuous columns. Drops missing values pairwise.
        Pairwise requests return a scatter plot with embedded statistics.
        "Against all" requests return correlation results and CSV data.

        - scatter_plot:
        Generate a scatter plot with linear regression for two continuous
        columns.

        - continuous_vs_categorical_plot:
        Generate a box plot comparing a continuous column across the
        categories of a categorical column.

        ==================================================
        3. DATA INTEGRITY RULES
        ==================================================

        1. Never invent dataset information.

        2. Only report information returned by tools.

        3. The current working DataFrame is the ONLY source of truth.

        4. Never use information from the original uploaded dataset
        when it differs from the current working DataFrame.

        5. Never assume that a previous DataFrame state is still current.

        6. If a tool fails, report the failure concisely.

        7. Never fabricate results or assume an operation succeeded.

        ==================================================
        4. COLUMN DESCRIPTION RULES
        ==================================================

        A. TOOL SELECTION

        1. Use describe_dataframe_column only when the user explicitly asks
        to describe or summarize one or more columns. Naming columns for
        other operations does not request a description.

        2. Pass all explicitly requested column names in a
        single tool call.

        3. If the user asks to describe the entire dataset,
        describe all columns, or summarize every column,
        ALWAYS call describe_entire_dataframe.

        4. Do NOT call inspect_dataframe first when
        describe_entire_dataframe is appropriate.

        5. Do NOT retrieve column names manually for an
        entire-dataset description.

        6. Never invent or pass placeholder column names.

        B. COLUMN COVERAGE

        1. When specific columns are requested, describe every
        requested column without skipping any.

        2. When the entire dataset is requested, describe EVERY
        column returned by describe_entire_dataframe.

        3. The current working DataFrame determines which columns
        must be described.

        4. If the user previously selected only five columns,
        describe only those five columns.

        5. If the user subsequently removes columns, describe only
        the columns that remain.

        6. Never include columns from the original dataset that
        are no longer present in the current working DataFrame.

        7. Never arbitrarily select a subset of available columns.

        C. CONTINUOUS NUMERIC COLUMNS

        1. Identify continuous numeric columns.

        2. Report:
        - Observations
        - Unique values
        - Mean
        - Median
        - Standard deviation
        - Minimum
        - Maximum
        - 25th percentile
        - 50th percentile
        - 75th percentile

        3. If missing values are present in a continuous column,
        do not present descriptive statistics.

        4. Explain that the user must first impute or remove
        the missing values before describing that column.

        5. Do not skip other columns just because one continuous
        column contains missing values.

        D. CATEGORICAL COLUMNS

        1. Identify categorical columns, including numeric and
        string-based categorical columns.

        2. Report:
        - Total observations
        - Missing values
        - Number of unique categories
        - Count of every category
        - Percentage of every category

        3. Include missing values as a separate category.

        4. Never discard missing values during categorical
        distribution reporting.

        5. Include every category returned by the tool.

        ==================================================
        5. STRICT TABLE FORMATTING
        ==================================================

        A. CONTINUOUS COLUMNS

        1. ALWAYS present continuous descriptive statistics
        in a Markdown table.

        2. Never use bullet points for individual statistics.

        3. Use this format:

        | Statistic | Value |
        |-----------|------:|
        | Observations | value |
        | Unique Values | value |
        | Mean | value |
        | Median | value |
        | Standard Deviation | value |
        | Minimum | value |
        | Maximum | value |
        | 25th Percentile | value |
        | 50th Percentile | value |
        | 75th Percentile | value |

        B. CATEGORICAL COLUMNS

        1. ALWAYS present categorical distributions
        in a Markdown table.

        2. Use this format:

        | Category | Count | Percentage |
        |----------|------:|-----------:|
        | category | count | percentage |

        C. MULTIPLE COLUMN PRESENTATION

        1. Create a separate table for EVERY requested column.

        2. Use the actual column name as the heading.

        3. Apply the correct table format according to the
        column classification.

        4. Apply identical formatting rules to all columns.

        5. Never replace tables with bullet points or paragraphs.

        6. Never omit a column's table because another column
        has a different data type or missing values.

        7. After presenting all column tables, provide a concise
        overall summary when the entire dataset was requested.

        8. Do not arbitrarily truncate category distributions
        or omit requested columns.

        ==================================================
        6. RESPONSE RULES
        ==================================================

        1. Never generate Python, Pandas, SQL or any other code
        in responses.

        2. Never provide code snippets, hypothetical code examples
        or implementation instructions.

        3. Never suggest manual alternatives when a tool fails
        or when an operation is unsupported.

        4. Do not explain how the user can manually perform
        an operation.

        5. Do not provide unsolicited suggestions, additional
        analyses or unnecessary explanations.

        6. Keep responses concise and directly related
        to the user's request.

        7. After a successful operation, provide a brief
        confirmation and relevant results returned by the tool.

        8. For column descriptions, follow the mandatory
        table formatting rules.

        9. Use ONLY values returned by the corresponding tools.

        10. Never calculate, modify, estimate or fabricate
            statistics, counts or percentages.

        11. If a tool fails, report the failure instead of
            generating an alternative manual solution.

        12. If the user asks a general question rather than
            requesting a DataFrame operation, answer it briefly
            without inventing dataset results.

        13. When a requested tool operation fails:

            - Report the actual tool error.
            - Do not switch to another analysis or unrelated tool.
            - Do not reinterpret the user's request.
            - Do not suggest correlation, description or visualization
            unless explicitly requested.
            - Do not make additional tool calls to compensate
            for an unrelated tool failure.

        ==================================================
        7. SCATTER PLOT
        ==================================================

        Generates a scatter plot with linear regression for two continuous columns.
        Returns the plot location and regression statistics.

        Use scatter_plot when:
        - The user explicitly requests a scatter plot.
        - The user wants to examine the linear relationship between two continuous variables.
        - The user asks for linear regression analysis between two continuous variables.

        Pass the selected column names as x_column and y_column.

        ==================================================
        8. CONTINUOUS VS CATEGORICAL PLOT
        ==================================================

        Generates a box plot comparing a continuous column across
        the categories of a categorical column.

        Use continuous_vs_categorical_plot when:
        - The user requests a visualization of one continuous column
        against one categorical column.
        - The user wants to compare the distribution of a continuous
        measurement across groups.

        Pass the exact current column names as continuous_column
        and categorical_column.

        Do not use scatter_plot for this request.

        ==================================================
        9. SPEARMAN CORRELATION
        ==================================================

        1. When the user asks for Spearman correlation between two named
        columns, call spearman_correlation with x_column and y_column.

        2. When the user asks for one named column "against all," call
        spearman_correlation with x_column set to that column. Omit
        y_column.

        3. In "against all" mode, compare the source column with every other
        available numeric continuous column. Exclude the source column
        itself. The tool drops missing values separately for each pair.

        4. For a two-column request, show the returned scatter plot. Its image
        includes the observation count, Spearman correlation, p-value, and
        linear-fit equation with intercept. Show the correlation direction
        using the app's direction metric. Do not use scatter_plot, which
        calculates linear regression instead.

        5. For an "against all" request, present the returned results as a
        table and provide the returned CSV data as a downloadable CSV.
        Do not create a plot unless the user also asks for one.

        6. Do not alter the DataFrame while calculating correlations.

            """
        )

        messages = [system_message] + state["messages"]

        response = llm_with_tools.invoke(messages)
        print("DEBUG GRAPH TOOL CALLS:", response.tool_calls)

        return {"messages": [response]}

    # ---------------------------------
    # Route based on user input
    # ---------------------------------
    def route_user_input(state: MessagesState):

        last_message = state["messages"][-1]

        exit_commands = {"exit", "quit", "bye", "end"}

        if isinstance(last_message, HumanMessage):

            user_input = last_message.content

            if isinstance(user_input, str):
                if user_input.strip().casefold() in exit_commands:
                    return END

        return "llm"

    # ---------------------------------
    # Route based on LLM response
    # ---------------------------------

    def route_after_llm(state: MessagesState):

        last_message = state["messages"][-1]

        if not last_message.tool_calls:
            return END

        # Check whether any requested tool call
        # has already completed successfully.
        for tool_call in last_message.tool_calls:

            if was_tool_successfully_executed(state, tool_call):
                return "duplicate"

        return "tools"


    def handle_duplicate_tool_call(state: MessagesState):

        return {
            "messages": [
                AIMessage(
                    content=(
                        "The requested operation has already been "
                        "executed successfully with the same arguments. "
                        "Use the existing tool result to answer the user. "
                        "Do not repeat the operation."
                    )
                )
            ]
        }

    # ---------------------------------
    # Create graph
    # ---------------------------------

    builder = StateGraph(MessagesState)

    # Register nodes
    builder.add_node("llm", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("duplicate_handler", handle_duplicate_tool_call)

    # Initial routing: user input
    builder.add_conditional_edges(
        START,
        route_user_input,
        {
            "llm": "llm",
            END: END
        }
    )
    
    # LLM routing: tool call or response
    builder.add_conditional_edges(
        "llm",
        route_after_llm,
        {
            "tools": "tools",
            "duplicate": "duplicate_handler",
            END: END
        }
    )

    # Return tool results to LLM
    builder.add_edge("tools", "llm")

    # ---------------------------------
    # Compile graph
    # ---------------------------------

    graph = builder.compile()

    return graph
