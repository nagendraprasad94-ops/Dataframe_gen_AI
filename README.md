# GenAI DataFrame Agent

## Project Overview

GenAI DataFrame Agent is an AI-powered data analysis application designed to simplify and automate tabular data manipulation and analysis through natural-language instructions.

The application combines Large Language Models (LLMs), LangGraph, LangChain, Model Context Protocol (MCP), Pandas, and Streamlit to create an interactive, agent-based workflow. Instead of manually writing Python or Pandas code for every operation, users can interact with their datasets using natural language. The LLM interprets the request, determines the appropriate operation, and routes it to the corresponding tool.

The application follows a modular and extensible architecture, separating the user interface, agent orchestration, MCP server, and data-processing tools.

## Demo Video

Watch the GenAI DataFrame Agent demonstration on LinkedIn:

[Watch the project demo on LinkedIn](https://lnkd.in/p/gTcFGTX9)

## Core Architecture

The application consists of four major components:

### 1. Streamlit User Interface

Streamlit provides the interactive frontend for the application.

Responsibilities include:
- Uploading CSV datasets.
- Displaying dataset information and automatic profiling results.
- Accepting natural-language instructions.
- Displaying conversation history and intermediate analysis results.
- Previewing the updated DataFrame.
- Providing processed dataset downloads in CSV and Excel formats.
- Supporting human-in-the-loop decisions during data processing.

### 2. LangGraph Agent Workflow

LangGraph manages the agent's execution flow using a StateGraph.

The workflow follows an iterative agentic architecture:

1. The user submits a natural-language request.
2. The LLM interprets the request and determines the appropriate action.
3. A conditional router directs the request to the relevant tool or operation.
4. The selected tool executes the operation.
5. The tool result is returned and the shared state is updated.
6. The LLM evaluates the result and determines whether another operation is required or whether a final response can be returned.

This cycle continues until the request is completed.

The shared state maintains the conversation history and the context required for successive operations.

### 3. MCP Server

The Model Context Protocol (MCP) server exposes data-processing capabilities as structured tools.

It provides a standardized interface between the agent and the underlying data-processing functions. This keeps the agent orchestration independent of the implementation details of individual tools.

### 4. Data Processing Tools

Pandas-based tools perform the actual operations on the dataset.

These tools are organized into modular components, allowing the application to support different categories of operations, including:

- Data loading and inspection.
- Row filtering and column selection.
- DataFrame manipulation.
- Statistical analysis.
- Correlation analysis.
- Data visualization.
- Dataset export and related operations.

The LLM determines which tools to invoke, while Python functions perform the actual computations.

## Data Management

The application maintains a distinction between the original uploaded dataset and the working dataset.

Key design considerations include:

- Preserving the original dataset.
- Maintaining a working copy for data manipulation.
- Persisting processed data for backend tool access.
- Supporting undo and redo through dataset snapshots.
- Synchronizing the application state with the processed dataset.

## Design Philosophy

The project is built around modularity, extensibility, and human-in-the-loop interaction.

The LLM is responsible for understanding user instructions and deciding which operation should be performed. Deterministic Python tools handle data manipulation and statistical computations.

This separation makes the application more predictable, easier to maintain, and extensible. Additional tools and analytical workflows can be introduced without redesigning the entire agent architecture.

The long-term objective is to develop a general-purpose, conversational data analysis assistant that can handle routine data-processing tasks as well as more advanced analytical workflows.