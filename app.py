
from dotenv import load_dotenv

load_dotenv()

import asyncio
import threading
import time

import pandas as pd
import streamlit as st

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)
import re
import json
from df_gen_ai.agents.graph import build_graph
from df_gen_ai.tools.dataframe_tools import (
    initialize_dataset,
    load_dataframe,
    profile_dataframe,
    impute_numeric_columns,
    undo_dataframe,
    redo_dataframe,
    reset_dataframe,
    clear_dataset
)
from pathlib import Path
from io import BytesIO
# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="DataFrame AI Agent",
    page_icon="🤖",
    layout="wide"
)


# =========================================
# INITIALIZE SESSION STATE
# =========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_ended" not in st.session_state:
    st.session_state.conversation_ended = False

if "dataframe" not in st.session_state:
    st.session_state.dataframe = None

if "dataset_id" not in st.session_state:
    st.session_state.dataset_id = None

if "upload_generation" not in st.session_state:
    st.session_state.upload_generation = 0

if "dataset_profile" not in st.session_state:
    st.session_state.dataset_profile = None

if "imputation_decision" not in st.session_state:
    st.session_state.imputation_decision = None

if "imputation_strategy" not in st.session_state:
    st.session_state.imputation_strategy = None

if "column_description" not in st.session_state:
    st.session_state.column_description = None

if "conversation_turns" not in st.session_state:
    st.session_state.conversation_turns = []

# =========================================
# APPLICATION HEADER
# =========================================

st.title("DataFrame AI Agent")

st.caption(
    "Local analysis powered by LangGraph, MCP and Ollama"
)


# =========================================
# PERSISTENT ASYNCHRONOUS RUNTIME
# =========================================

class AsyncRuntime:

    def __init__(self):

        self.loop = asyncio.new_event_loop()

        self.thread = threading.Thread(
            target=self.loop.run_forever,
            daemon=True
        )

        self.thread.start()

    def run(self, coroutine):

        future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop
        )

        return future.result()


@st.cache_resource
def get_runtime():

    return AsyncRuntime()


# =========================================
# INITIALIZE LANGGRAPH
# =========================================

@st.cache_resource
def get_graph():
    print("BUILD_GRAPH IMPORTED FROM:", build_graph.__code__.co_filename)

    runtime = get_runtime()
    return runtime.run(build_graph())


# =========================================
# SIDEBAR: CSV UPLOAD
# =========================================

with st.sidebar:

    st.header("Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        key=f"csv_upload_{st.session_state.upload_generation}",
    )
    if uploaded_file is not None:

        dataset_id = (
            uploaded_file.name,
            uploaded_file.size
        )

        # Load only when a new file is uploaded
        if dataset_id != st.session_state.dataset_id:

            try:

                # Load uploaded CSV
                df = pd.read_csv(uploaded_file)

                # Save dataset for MCP backend
                initialize_dataset(df)

                # Automatically profile uploaded dataset
                profile = profile_dataframe()

                # Update session state after successful profiling
                st.session_state.dataframe = df
                st.session_state.dataset_profile = profile
                st.session_state.dataset_id = dataset_id

                # Reset conversation and visualizations for the new dataset
                st.session_state.messages = []
                st.session_state.conversation_ended = False
                st.session_state.conversation_turns = []
                st.session_state.column_description = None

                # Reset imputation decisions
                st.session_state.imputation_decision = None
                st.session_state.imputation_strategy = None

                # Reset previous widget selections
                st.session_state.pop(
                    "imputation_choice",
                    None
                )

                st.session_state.pop(
                    "numeric_imputation_strategy",
                    None
                )

                st.success(
                    "Dataset loaded and profiled successfully!"
                )

            except Exception as e:

                st.error(
                    f"Unable to load or profile CSV: {e}"
                )

    # =====================================
    # DATASET INFORMATION
    # =====================================

    if st.session_state.dataframe is not None:

        df = st.session_state.dataframe

        st.divider()

        st.subheader("Dataset information")

        st.metric("Rows", df.shape[0])

        st.metric("Columns", df.shape[1])

        st.caption(
            f"File: {st.session_state.dataset_id[0]}"
        )
        # DOWNLOAD DATASET
        st.divider()
        st.subheader("Download Dataset")

        download_df = load_dataframe()

        # CSV Download
        csv_data = download_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="processed_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )

        # Excel Download
        excel_buffer = BytesIO()

        download_df.to_excel(
            excel_buffer,
            index=False,
            engine="openpyxl"
        )

        st.download_button(
            label="Download Excel",
            data=excel_buffer.getvalue(),
            file_name="processed_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )


# =========================================
# AUTOMATIC DATASET PROFILING REPORT
# =========================================

if st.session_state.dataset_profile is not None:

    profile = st.session_state.dataset_profile

    st.divider()

    st.subheader("Dataset Profiling Report")

    # -------------------------------------
    # Dataset dimensions
    # -------------------------------------

    st.write("### Dataset dimensions")

    col1, col2 = st.columns(2)

    col1.metric(
        "Rows",
        profile["dimensions"]["rows"]
    )

    col2.metric(
        "Columns",
        profile["dimensions"]["columns"]
    )

    # -------------------------------------
    # Data type distribution
    # -------------------------------------

    st.write("### Data type distribution")

    dtype_df = pd.DataFrame(
        list(profile["data_types"].items()),
        columns=["Data type", "Column count"]
    )

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------
    # Missing value summary
    # -------------------------------------

    missing = profile["missing_values"]

    st.write("### Missing value summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total missing values",
        f"{missing['total']:,}"
    )

    col2.metric(
        "Missing percentage",
        f"{missing['percentage']}%"
    )

    col3.metric(
        "Columns with missing values",
        missing["columns_with_missing_values"]
    )

    col4.metric(
        "Fully missing columns",
        missing["fully_missing_columns"]
    )

    # -------------------------------------
    # Column-wise missing value report
    # -------------------------------------

    with st.expander("View column-wise missing values"):

        missing_df = pd.DataFrame(
            profile["column_missing_summary"]
        )

        st.dataframe(
            missing_df,
            use_container_width=True,
            height=400,
            hide_index=True
        )

    # -------------------------------------
    # Fully missing columns
    # -------------------------------------

    if profile["fully_missing_column_names"]:

        with st.expander("View completely empty columns"):

            st.dataframe(
                pd.DataFrame({
                    "Column name": profile[
                        "fully_missing_column_names"
                    ]
                }),
                use_container_width=True,
                hide_index=True
            )

    # =====================================
    # MISSING VALUE IMPUTATION DECISION
    # =====================================

    if missing["total"] > 0:

        st.divider()

        st.subheader("Missing Value Treatment")

        st.write(
            "The uploaded dataset contains missing values. "
            "Would you like to impute them?"
        )

        numeric_columns = profile[
            "numeric_missing_columns"
        ]

        non_numeric_columns = profile[
            "non_numeric_missing_columns"
        ]

        decision = st.radio(
            "Choose your preference",
            ["Not now", "Yes, I want to impute"],
            key="imputation_choice"
        )

        if decision == "Yes, I want to impute":

            # Numeric columns
            if numeric_columns:

                st.write(
                    f"Numeric columns with missing values: "
                    f"{len(numeric_columns)}"
                )

                strategy = st.radio(
                    "Select an imputation method for numeric columns",
                    ["Mean", "Median", "Mode"],
                    key="numeric_imputation_strategy"
                )

            else:

                strategy = None

                st.info(
                    "There are no numeric columns with missing values."
                )

            # Non-numeric columns
            if non_numeric_columns:

                st.info(
                    f"{len(non_numeric_columns)} non-numeric "
                    "columns also contain missing values. "
                    "A separate imputation strategy will be required."
                )

            # Fully missing columns
            if missing["fully_missing_columns"] > 0:

                st.warning(
                    f"{missing['fully_missing_columns']} columns "
                    "are completely empty. Mean, median and mode "
                    "cannot provide meaningful imputation for them."
                )

            # Apply imputation
            if st.button("Apply imputation"):

                if strategy:

                    try:

                        result = impute_numeric_columns(strategy)

                        # Update DataFrame
                        st.session_state.dataframe = load_dataframe()

                        # Refresh profiling report
                        st.session_state.dataset_profile = profile_dataframe()

                        # Record imputation decision
                        st.session_state.imputation_decision = "yes"
                        st.session_state.imputation_strategy = strategy

                        st.success(
                            "Imputation completed successfully!"
                        )

                        st.write(
                            f"**Strategy:** "
                            f"{result['strategy'].capitalize()}"
                        )

                        st.write(
                            f"**Columns imputed:** "
                            f"{result['columns_imputed']}"
                        )

                        st.write(
                            f"**Values filled:** "
                            f"{result['total_values_filled']:,}"
                        )

                        st.write(
                            f"**Completely empty columns skipped:** "
                            f"{result['columns_skipped']}"
                        )

                    except Exception as e:

                        st.error(
                            f"Imputation failed: {e}"
                        )

                else:

                    st.warning(
                        "No numeric columns available for imputation. "
                        "Non-numeric columns require a separate strategy."
                    )

        else:

            if st.button("Continue without imputation"):

                st.session_state.imputation_decision = "no"

                st.session_state.imputation_strategy = None

                st.success(
                    "Missing values will be left unchanged."
                )

    else:

        st.success(
            "No missing values detected. Imputation is not required."
        )


# =========================================
# CHAT INTERFACE
# =========================================

st.divider()

st.subheader("Chat with your DataFrame Agent")

############################################
#COLUMN DESCRIPTION RENDERING FUNCTION
############################################
def render_column_description(description):

    if not description or not description.get("results"):
        return

    st.subheader("Column Description")

    results = description["results"]

    continuous_data = []
    categorical_data = []
    missing_columns = []

    for item in results:

        if item.get("status") == "missing_values_found":
            missing_columns.append({
                "Column": item["column"],
                "Message": item["message"]
            })

        elif item.get("type") == "continuous":
            continuous_data.append({
                "Column": item["column"],
                "Count": item["count"],
                "Unique Values": item["unique_values"],
                "Mean": item["mean"],
                "Median": item["median"],
                "Standard Deviation": item["std"],
                "Minimum": item["min"],
                "Maximum": item["max"],
                "25th Percentile": item["25_percentile"],
                "50th Percentile": item["50_percentile"],
                "75th Percentile": item["75_percentile"]
            })

        elif item.get("type") == "categorical":
            for category in item["category_counts"]:
                categorical_data.append({
                    "Column": item["column"],
                    "Category": category["category"],
                    "Count": category["count"],
                    "Percentage": category["percentage"]
                })

    if continuous_data:
        st.markdown("### Continuous Variables")
        st.dataframe(
            pd.DataFrame(continuous_data),
            hide_index=True,
            use_container_width=True
        )

    if categorical_data:
        st.markdown("### Categorical Variables")
        categorical_df = pd.DataFrame(categorical_data)

        grouped_data = (
            categorical_df
            .groupby("Column")
            .apply(
                lambda group: ", ".join(
                    f"{row['Category']}: {row['Count']} ({row['Percentage']}%)"
                    for _, row in group.iterrows()
                ),
                include_groups=False
            )
            .reset_index(name="Category Distribution")
        )

        st.dataframe(
            grouped_data,
            hide_index=True,
            use_container_width=True
        )

    if missing_columns:
        st.markdown("### Columns with Missing Values")
        st.dataframe(
            pd.DataFrame(missing_columns),
            hide_index=True,
            use_container_width=True
        )

# =========================================
# CHAT HISTORY AND LATEST INTERACTION
# =========================================

# CHRONOLOGICAL CONVERSATION HISTORY

for turn_number, turn in enumerate(st.session_state.conversation_turns, start=1):
    st.markdown(f"#### Turn {turn_number}")
    if turn.get("user_query"):
        with st.chat_message("user"):
            st.write(turn["user_query"])

    with st.chat_message("assistant"):
        assistant_response = turn.get("assistant_response", "")
        assistant_response = re.sub(
            r"!\[[^\]]*\]\([^)]+\)",
            "",
            assistant_response,
        ).strip()
        st.write(assistant_response)

        # Render column description for this conversation turn
        description = turn.get("column_description")

        if description:
            render_column_description(description)
        
        visualization = turn.get("visualization")
        if visualization:
            st.image(visualization["image_bytes"], width=550)

            st.download_button(
                label="Download plot",
                data=visualization["image_bytes"],
                file_name="plot.png",
                mime="image/png",
                key=f"download_plot_{turn_number}",
            )

            if visualization.get("plot_type") == "continuous_vs_categorical":
                st.caption(
                    f"Box plot: {visualization['continuous_column']} by "
                    f"{visualization['categorical_column']}"
                )

                col1, col2, col3 = st.columns(3)
                col1.metric("Observations", visualization["observations"])
                col2.metric("Categories", visualization["category_count"])
                col3.metric("Rows excluded", visualization["excluded_rows"])

            elif visualization.get("plot_type") == "spearman_pair":
                st.caption(
                    f"Spearman correlation: {visualization['x_column']} vs "
                    f"{visualization['y_column']}"
                )

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Observations", visualization["observations"])
                col2.metric(
                    "Spearman ρ",
                    f"{visualization['spearman_rho']:.4f}",
                )
                col3.metric("P-value", f"{visualization['p_value']:.3e}")

                rho = visualization["spearman_rho"]
                direction = (
                    "Positive" if rho > 0
                    else "Negative" if rho < 0
                    else "No correlation"
                )
                col4.metric("Direction", direction)

            else:
                st.caption(
                    f"Scatter plot: {visualization['x_column']} vs "
                    f"{visualization['y_column']}"
                )

                col1, col2, col3 = st.columns(3)
                col1.metric("Observations", visualization["observations"])
                col2.metric("R²", f"{visualization['r_squared']:.4f}")
                col3.metric("P-value", f"{visualization['p_value']:.3e}")

                col1, col2, col3 = st.columns(3)
                col1.metric("Slope", f"{visualization['slope']:.4f}")
                col2.metric("Intercept", f"{visualization['intercept']:.4f}")
                col3.metric("Standard Error", f"{visualization['standard_error']:.4f}")
        spearman_results = turn.get("spearman_results")
        if spearman_results:
            st.markdown(
                f"**Spearman correlation against all continuous columns "
                f"for `{spearman_results['source_column']}`**"
            )

            results_df = pd.DataFrame(spearman_results["results"])
            st.dataframe(
                results_df,
                hide_index=True,
                use_container_width=True,
            )

            st.download_button(
                label="Download Spearman results (CSV)",
                data=spearman_results["csv"],
                file_name=(
                    f"spearman_{spearman_results['source_column']}_against_all.csv"
                ),
                mime="text/csv",
                key=f"download_spearman_{turn_number}",
            )    
    snapshot = turn.get("dataframe_snapshot")
    if snapshot is not None:
        st.caption("DataFrame preview after this turn")
        st.dataframe(snapshot.head(10), use_container_width=True)

    st.divider()

if st.session_state.dataframe is None:
    st.info("Upload a CSV file using the sidebar to begin.")
elif not st.session_state.conversation_turns:
    st.subheader("Dataset Preview")
    st.dataframe(
        st.session_state.dataframe.head(10),
        use_container_width=True
    )


# =========================================
# DATAFRAME UNDO / REDO CONTROLS
# =========================================

def record_operation_turn(message):
    """Save an undo, redo, or reset result in the conversation history."""
    st.session_state.messages.append(
        AIMessage(content=message)
    )

    st.session_state.conversation_turns.append({
        "user_query": None,
        "assistant_response": message,
        "dataframe_snapshot": st.session_state.dataframe.copy(deep=True),
        "visualization": None,
    })


if st.session_state.dataframe is not None:

    st.divider()
    st.subheader("Dataset Operations")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("↶ Undo", use_container_width=True):
            try:
                undo_dataframe()
                st.session_state.dataframe = load_dataframe()
                st.session_state.dataset_profile = profile_dataframe()

                df = st.session_state.dataframe
                record_operation_turn(
                    "Undo completed successfully. The previous DataFrame "
                    f"state has been restored. Current dimensions: "
                    f"{df.shape[0]} rows and {df.shape[1]} columns."
                )
                st.rerun()

            except ValueError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(f"Undo failed: {e}")

    with col2:
        if st.button("↷ Redo", use_container_width=True):
            try:
                redo_dataframe()
                st.session_state.dataframe = load_dataframe()
                st.session_state.dataset_profile = profile_dataframe()

                df = st.session_state.dataframe
                record_operation_turn(
                    "Redo completed successfully. The previously undone "
                    f"operation has been restored. Current dimensions: "
                    f"{df.shape[0]} rows and {df.shape[1]} columns."
                )
                st.rerun()

            except ValueError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(f"Redo failed: {e}")

    with col3:
        if st.button("Reset to Original", use_container_width=True):
            try:
                reset_dataframe()
                st.session_state.dataframe = load_dataframe()
                st.session_state.dataset_profile = profile_dataframe()
                st.session_state.messages = []
                st.session_state.conversation_turns = []
                st.session_state.column_description = None

                df = st.session_state.dataframe
                record_operation_turn(
                    "Reset completed successfully. The DataFrame has been "
                    f"restored to its original uploaded state. Current "
                    f"dimensions: {df.shape[0]} rows and {df.shape[1]} columns."
                )
                st.rerun()

            except Exception as e:
                st.error(f"Reset failed: {e}")
# =========================================
# CHAT INPUT AND EXIT HANDLING
# =========================================

EXIT_COMMANDS = {
    "exit",
    "quit",
    "bye",
    "end"
}

query = st.chat_input(
    "Ask something about your dataset..."
)


if query:

    # -------------------------------------
    # Exit handling
    # -------------------------------------

    if query.strip().casefold() in EXIT_COMMANDS:

        clear_dataset()

        st.session_state.messages = []
        st.session_state.conversation_turns = []
        st.session_state.dataframe = None
        st.session_state.dataset_id = None
        st.session_state.dataset_profile = None
        st.session_state.column_description = None
        st.session_state.imputation_decision = None
        st.session_state.imputation_strategy = None
        st.session_state.upload_generation += 1
        st.session_state.conversation_ended = True

        st.rerun()

    # -------------------------------------
    # Normal message processing
    # -------------------------------------

    st.session_state.conversation_ended = False

    if st.session_state.dataframe is None:

        st.warning(
            "Please upload a CSV file first."
        )

    else:
        # Record the start of the new interaction
        message_start_index = len(st.session_state.messages)

        # Add user message
        human_message = HumanMessage(
            content=query
        )

        st.session_state.messages.append(
            human_message
        )

        with st.chat_message("user"):

            st.write(query)

        # ---------------------------------
        # Invoke LangGraph
        # ---------------------------------

        with st.chat_message("assistant"):

            with st.spinner("Agent is analysing..."):

                try:

                    start_time = time.perf_counter()

                    graph = get_graph()
                    print("\n========== COMPILED GRAPH ==========")
                    print(graph.get_graph().draw_mermaid())
                    print("====================================\n")

                    runtime = get_runtime()

                    result = runtime.run(
                        graph.ainvoke(
                            {
                                "messages": st.session_state.messages
                            },
                            config={
                                "recursion_limit": 6,
                                "max_concurrency": 1
                            }
                        )
                    )

                    execution_time = (
                        time.perf_counter() - start_time
                    )
                    for debug_message in result["messages"][message_start_index:]:
                        if isinstance(debug_message, AIMessage):
                            for tool_call in getattr(debug_message, "tool_calls", []):
                                print(
                                    "DEBUG TOOL CALL:",
                                    tool_call.get("name"),
                                    tool_call.get("args"),
                                )
                        elif isinstance(debug_message, ToolMessage):
                            print("DEBUG TOOL RESULT:", debug_message.name, debug_message.content)

                    st.session_state.column_description = None
                    current_column_description = None
                    current_visualization = None
                    current_spearman_results = None
                    # Process only messages generated during the current interaction
                    for message_index in range(
                        message_start_index,
                        len(result["messages"])
                    ):

                        message = result["messages"][message_index]

                        if not isinstance(message, ToolMessage):
                            continue

                        # Capture column descriptions
                        if message.name in [
                            "describe_dataframe_column",
                            "describe_entire_dataframe"
                        ]:
                           current_column_description = json.loads(
                               message.content[0]["text"]
                          )
                        # Capture scatter plot results
                        elif message.name in {"scatter_plot","continuous_vs_categorical_plot",}:

                            scatter_result = json.loads(
                                message.content[0]["text"]
                            )

                            if scatter_result.get("status") == "success":

                                plot_path = Path(scatter_result["plot_path"])

                                # Verify temporary image exists before reading
                                if not plot_path.is_file():

                                    st.warning(
                                        "Scatter plot image is no longer available. "
                                        "Please generate the plot again."
                                    )

                                    continue

                                # Read image into memory
                                image_bytes = plot_path.read_bytes()

                                # Delete temporary file
                                plot_path.unlink(missing_ok=True)
                                current_visualization = {
                                    **scatter_result,
                                    "image_bytes": image_bytes,
                                }
                        elif message.name == "spearman_correlation":
                            spearman_result = json.loads(message.content[0]["text"])

                            if spearman_result.get("status") == "success":
                                if spearman_result.get("analysis_type") == "pair":
                                    plot_path = Path(spearman_result["plot_path"])

                                    if plot_path.is_file():
                                        image_bytes = plot_path.read_bytes()
                                        plot_path.unlink(missing_ok=True)

                                        current_visualization = {
                                            **spearman_result,
                                            "plot_type": "spearman_pair",
                                            "image_bytes": image_bytes,
                                        }
                                    else:
                                        st.warning("The Spearman plot image is unavailable.")

                                elif spearman_result.get("analysis_type") == "against_all":
                                    current_spearman_results = spearman_result


                    # Keep the LangGraph message history for the agent.
                    st.session_state.messages = result["messages"]

                    # Reload the latest DataFrame from backend storage.
                    st.session_state.dataframe = load_dataframe()

                    # Find the assistant's response for this interaction.
                    response = next(
                        (
                            message
                            for message in reversed(
                                st.session_state.messages[message_start_index + 1:]
                            )
                            if isinstance(message, AIMessage) and message.content
                        ),
                        None,
                    )

                    # Save the question, answer, DataFrame snapshot, and optional plot together.
                    st.session_state.conversation_turns.append({
                        "user_query": query,
                        "assistant_response": str(response.content) if response else "",
                        "dataframe_snapshot": st.session_state.dataframe.copy(deep=True),
                        "spearman_results": current_spearman_results,
                        "column_description": current_column_description,
                        "visualization": current_visualization,  
                    })

                    st.divider()

                    st.caption(
                        f"Total execution time: "
                        f"{execution_time:.2f} seconds"
                    )

                    # Refresh UI to display updated DataFrame
                    st.rerun()

                except Exception as e:

                    # Remove failed user message from history
                    if (
                        st.session_state.messages
                        and isinstance(
                            st.session_state.messages[-1],
                            HumanMessage
                        )
                    ):

                        st.session_state.messages.pop()

                    #st.error(f"Agent error: {e}")
                    st.exception(e)


# =========================================
# EXIT CONFIRMATION
# =========================================

if st.session_state.conversation_ended:

    st.success(
        "Conversation ended. Your dataset is still loaded."
    )


# =========================================
# CLEAR CONVERSATION
# =========================================

if st.session_state.messages:

    if st.button("Clear conversation"):

        st.session_state.messages = []
        st.session_state.conversation_turns = []
        st.session_state.column_description = None

        st.session_state.conversation_ended = False

        st.rerun()
