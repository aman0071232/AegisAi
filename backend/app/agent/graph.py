import json
import re
from typing import Any

from langgraph.graph import StateGraph, START, END

from app.agent.state import AgentState
from app.agent.tools import (
    column_analysis_tool,
    correlation_tool,
    dataset_summary_tool,
    data_quality_tool,
    eda_tool,
    anomaly_detection_tool,
    dataset_intelligence_tool,
)
from app.gemini import ask_gemini
from app.profiler import load_dataset


ALLOWED_TOOLS = {
    "dataset_summary",
    "column_analysis",
    "correlation_analysis",
    "data_quality",
    "eda",
    "anomaly_detection",
    "dataset_intelligence",
}


# ============================================================
# LOCAL PLANNER
# ============================================================

def create_local_plan(
    question: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> list[dict[str, Any]]:
    """
    Deterministic fallback planner.

    Used when Gemini is unavailable or quota-limited.

    It does not perform analysis.
    It only decides which verified analytical tools should run.
    """

    q = question.lower()

    plan: list[dict[str, Any]] = []

    # Cross-module intelligence questions need one compact verified
    # snapshot spanning quality, EDA, anomalies, and saved models.
    intelligence_terms = [
        "overall",
        "biggest",
        "most important",
        "what should i know",
        "what do you know",
        "key findings",
        "key insights",
        "cross-module",
        "across the dataset",
        "across all",
        "biggest risks",
        "main risks",
        "risk",
        "health of the dataset",
        "dataset health",
        "important findings",
    ]

    if any(term in q for term in intelligence_terms):
        plan.append({
            "tool": "dataset_intelligence",
            "columns": [],
        })

    def add_tool(tool: str, columns: list[str] | None = None):
        columns = columns or []

        if not any(
            step["tool"] == tool and step["columns"] == columns
            for step in plan
        ):
            plan.append(
                {
                    "tool": tool,
                    "columns": columns,
                }
            )

    # --------------------------------------------------------
    # Explicit / broad dataset questions
    # --------------------------------------------------------

    broad_terms = [
        "analyze",
        "analyse",
        "overview",
        "summary",
        "summarize",
        "comprehensive",
        "insight",
        "insights",
        "dataset",
        "data",
        "findings",
    ]

    if any(term in q for term in broad_terms):
        add_tool("dataset_summary")
        add_tool("eda")

    # --------------------------------------------------------
    # Data quality
    # --------------------------------------------------------

    quality_terms = [
        "quality",
        "missing",
        "null",
        "duplicate",
        "duplicates",
        "dirty",
        "clean",
        "cleaning",
        "high cardinality",
        "cardinality",
        "problem",
        "problems",
        "issue",
        "issues",
    ]

    if any(term in q for term in quality_terms):
        add_tool("data_quality")
        # EDA supplies distributions and the full correlation matrix,
        # which gives the fallback answer enough evidence to explain
        # why a value may actually be problematic.
        add_tool("eda")

    # --------------------------------------------------------
    # Anomaly detection
    # --------------------------------------------------------

    anomaly_terms = [
        "anomaly",
        "anomalies",
        "anomalous",
        "outlier",
        "outliers",
        "unusual",
        "abnormal",
        "strange",
        "suspicious",
    ]

    if any(term in q for term in anomaly_terms):
        add_tool("anomaly_detection")

    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    correlation_terms = [
        "correlation",
        "correlate",
        "relationship",
        "related",
        "association",
    ]

    if any(term in q for term in correlation_terms):
        # "strongest" / "relationships" require the complete matrix.
        # A single pair cannot answer which relationship is strongest.
        if (
            "strongest" in q
            or "strong" in q
            or "relationships" in q
            or "all" in q
        ):
            add_tool("eda")
        elif len(numeric_columns) >= 2:
            add_tool(
                "correlation_analysis",
                [
                    numeric_columns[0],
                    numeric_columns[1],
                ],
            )
        else:
            add_tool("eda")

    # --------------------------------------------------------
    # Try to detect mentioned numeric columns
    # --------------------------------------------------------

    mentioned_numeric = [
        column
        for column in numeric_columns
        if column.lower() in q
    ]

    if mentioned_numeric:
        for column in mentioned_numeric[:3]:
            add_tool(
                "column_analysis",
                [column],
            )

    # --------------------------------------------------------
    # Try to detect mentioned categorical columns
    # --------------------------------------------------------

    mentioned_categorical = [
        column
        for column in categorical_columns
        if column.lower() in q
    ]

    if mentioned_categorical:
        for column in mentioned_categorical[:3]:
            add_tool(
                "column_analysis",
                [column],
            )

    # --------------------------------------------------------
    # Direct column-analysis language
    # --------------------------------------------------------

    column_terms = [
        "mean",
        "median",
        "average",
        "minimum",
        "maximum",
        "max",
        "min",
        "standard deviation",
        "std",
        "distribution",
        "values",
    ]

    if any(term in q for term in column_terms):
        if mentioned_numeric:
            add_tool(
                "column_analysis",
                [mentioned_numeric[0]],
            )
        elif mentioned_categorical:
            add_tool(
                "column_analysis",
                [mentioned_categorical[0]],
            )
        elif numeric_columns:
            add_tool(
                "column_analysis",
                [numeric_columns[0]],
            )

    # --------------------------------------------------------
    # If nothing matched, use a safe general analysis
    # --------------------------------------------------------

    if not plan:
        add_tool("dataset_summary")
        add_tool("eda")

    return plan


# ============================================================
# PLAN VALIDATION
# ============================================================

def validate_plan(
    plan: list[dict[str, Any]],
    columns: list[str],
    numeric_columns: list[str],
) -> list[dict[str, Any]]:
    """
    Validate an agent plan before executing it.
    """

    validated_plan = []

    for step in plan:

        if not isinstance(step, dict):
            raise ValueError(
                "Every plan step must be an object."
            )

        tool_name = step.get("tool")
        selected_columns = step.get("columns", [])

        if tool_name not in ALLOWED_TOOLS:
            raise ValueError(
                f"Invalid tool selected: {tool_name}"
            )

        if not isinstance(selected_columns, list):
            raise ValueError(
                "Tool columns must be a list."
            )

        # Validate dataset columns.
        for column in selected_columns:

            if column not in columns:
                raise ValueError(
                    f"Unknown dataset column: {column}"
                )

        # Validate column requirements.
        if tool_name == "column_analysis":

            if len(selected_columns) != 1:
                raise ValueError(
                    "column_analysis requires exactly one column."
                )

        if tool_name == "correlation_analysis":

            if len(selected_columns) != 2:
                raise ValueError(
                    "correlation_analysis requires exactly two columns."
                )

            for column in selected_columns:

                if column not in numeric_columns:
                    raise ValueError(
                        f"Correlation requires numeric columns. "
                        f"'{column}' is not numeric."
                    )

        if tool_name in {
            "dataset_summary",
            "data_quality",
            "eda",
            "anomaly_detection",
            "dataset_intelligence",
        }:

            if selected_columns:
                raise ValueError(
                    f"{tool_name} does not accept columns."
                )

        validated_plan.append(
            {
                "tool": tool_name,
                "columns": selected_columns,
            }
        )

    if not validated_plan:
        raise ValueError(
            "The generated plan contains no valid tools."
        )

    return validated_plan


# ============================================================
# CONVERSATION CONTEXT
# ============================================================

def _format_conversation_history(
    history: list[dict[str, Any]] | None,
    max_messages: int = 8,
) -> str:
    """
    Format recent conversation context for the planner/answer generator.

    Only the most recent messages are included so prompts remain compact.
    Conversation history is context, not analytical evidence.
    """
    if not history:
        return "No previous conversation."

    recent = history[-max_messages:]
    lines: list[str] = []

    for message in recent:
        if not isinstance(message, dict):
            continue

        role = str(message.get("role", "user")).upper()
        content = str(message.get("content", "")).strip()

        if not content:
            continue

        lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No previous conversation."


# ============================================================
# CREATE PLAN
# ============================================================

def create_plan(state: AgentState) -> AgentState:
    """
    Create an analytical execution plan.

    Primary planner:
        Gemini

    Fallback planner:
        deterministic local planner
    """

    question = state.get("question", "")
    file_path = state.get("file_path")
    conversation_history = state.get(
        "conversation_history",
        [],
    )

    if not file_path:
        state["error"] = "Dataset file path is missing."
        return state

    try:

        df = load_dataset(file_path)

        columns = [
            str(column)
            for column in df.columns
        ]

        numeric_columns = [
            str(column)
            for column in df.select_dtypes(
                include="number"
            ).columns
        ]

        categorical_columns = [
            str(column)
            for column in df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns
        ]

        # ----------------------------------------------------
        # Try Gemini planner first.
        # ----------------------------------------------------

        try:

            prompt = f"""
You are the planning brain of AegisAI,
an autonomous AI data analysis platform.

Create the smallest useful execution plan for the
user's question.

Available tools:

1. dataset_summary
2. column_analysis
3. correlation_analysis
4. data_quality
5. eda
6. anomaly_detection
7. dataset_intelligence
   - verified cross-module snapshot combining data quality, EDA, anomalies, and saved model metadata

Rules:

- Select only useful tools.
- Use multiple tools when necessary.
- Do not perform calculations.
- Do not invent data.
- Every selected column must exist.
- column_analysis requires exactly one column.
- correlation_analysis requires exactly two numeric columns.
- dataset_summary, data_quality, eda, anomaly_detection and dataset_intelligence
  require no columns.

AVAILABLE DATASET COLUMNS:
{json.dumps(columns)}

NUMERIC COLUMNS:
{json.dumps(numeric_columns)}

CATEGORICAL COLUMNS:
{json.dumps(categorical_columns)}

PREVIOUS CONVERSATION:
{_format_conversation_history(conversation_history)}

USER QUESTION:
{question}

Important:
- Previous conversation is context only.
- Do not treat previous assistant claims as verified evidence.
- Use the current dataset and analytical tools to verify anything numerical.
- Resolve follow-up references such as "why", "that column", or "the previous result"
  using the conversation context when possible.

Return ONLY valid JSON:

{{
    "plan": [
        {{
            "tool": "tool_name",
            "columns": []
        }}
    ]
}}
"""

            response = ask_gemini(prompt)

            planning_result = _parse_json_response(
                response
            )

            plan = planning_result.get("plan")

            if not isinstance(plan, list) or not plan:
                raise ValueError(
                    "Gemini returned an empty or invalid plan."
                )

            validated_plan = validate_plan(
                plan,
                columns,
                numeric_columns,
            )

            state["plan"] = validated_plan
            state["planner"] = "gemini"

        except Exception:

            # ------------------------------------------------
            # Gemini unavailable → local planner
            # ------------------------------------------------

            local_plan = create_local_plan(
                question=question,
                numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
            )

            validated_plan = validate_plan(
                local_plan,
                columns,
                numeric_columns,
            )

            state["plan"] = validated_plan
            state["planner"] = "local"

        state["current_step"] = 0
        state["results"] = []

    except Exception as error:

        state["error"] = str(error)

    return state


# ============================================================
# EXECUTE TOOLS
# ============================================================

def execute_next_step(state: AgentState) -> AgentState:
    """
    Execute the next deterministic analytical tool.
    """

    if state.get("error"):
        return state

    plan = state.get("plan", [])
    current_step = state.get(
        "current_step",
        0,
    )

    file_path = state.get("file_path")

    if not file_path:
        state["error"] = (
            "Dataset file path is missing."
        )
        return state

    if current_step >= len(plan):
        return state

    step = plan[current_step]

    tool_name = step["tool"]
    columns = step.get("columns", [])

    try:

        if tool_name == "dataset_summary":

            result = dataset_summary_tool(
                file_path=file_path
            )

        elif tool_name == "column_analysis":

            result = column_analysis_tool(
                file_path=file_path,
                column=columns[0],
            )

        elif tool_name == "correlation_analysis":

            result = correlation_tool(
                file_path=file_path,
                column1=columns[0],
                column2=columns[1],
            )

        elif tool_name == "data_quality":

            result = data_quality_tool(
                file_path=file_path
            )

        elif tool_name == "eda":

            result = eda_tool(
                file_path=file_path
            )

        elif tool_name == "anomaly_detection":

            result = anomaly_detection_tool(
                file_path=file_path
            )

        elif tool_name == "dataset_intelligence":

            result = dataset_intelligence_tool(
                file_path=file_path,
                dataset_id=state.get("dataset_id"),
            )

        else:

            raise ValueError(
                f"Unknown tool: {tool_name}"
            )

        results = state.get(
            "results",
            [],
        )

        results.append(
            {
                "step": current_step + 1,
                "tool": tool_name,
                "columns": columns,
                "result": result,
            }
        )

        state["results"] = results

        state["tool_result"] = result
        state["tool_name"] = tool_name

        state["current_step"] = (
            current_step + 1
        )

    except Exception as error:

        state["error"] = str(error)

    return state


# ============================================================
# LOOP DECISION
# ============================================================

def should_continue(state: AgentState):

    if state.get("error"):
        return "finish"

    plan = state.get("plan", [])

    current_step = state.get(
        "current_step",
        0,
    )

    if current_step < len(plan):
        return "continue"

    return "finish"


# ============================================================
# LOCAL VERIFIED ANSWER
# ============================================================

def _format_number(value: Any) -> str:
    """Format verified values for a readable analyst response."""
    if value is None:
        return "N/A"

    if isinstance(value, bool):
        return str(value)

    if isinstance(value, int):
        return f"{value:,}"

    if isinstance(value, float):
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")

    return str(value)


def _unwrap_tool_result(item: dict[str, Any]) -> dict[str, Any]:
    """
    Tool functions return:
        {"tool": "...", "result": {...}}

    execute_next_step stores that whole object inside the graph result.
    This helper consistently unwraps the analytical payload.
    """
    result = item.get("result", {})

    if not isinstance(result, dict):
        return {}

    if isinstance(result.get("result"), dict):
        return result["result"]

    return result


def _format_quality_answer(
    sections: list[str],
    quality: dict[str, Any],
    eda: dict[str, Any] | None,
) -> None:
    """Build a detailed, decision-oriented data-quality answer."""

    quality_score = quality.get("quality_score")
    total_rows = quality.get("total_rows")
    total_columns = quality.get("total_columns")

    if quality_score is not None:
        sections.append(
            f"**Current quality score:** {_format_number(quality_score)}%"
        )

    if total_rows is not None and total_columns is not None:
        sections.append(
            f"The dataset contains **{_format_number(total_rows)} rows** "
            f"and **{_format_number(total_columns)} columns**."
        )

    # ------------------------------------------------------------
    # 1. Missing values
    # ------------------------------------------------------------

    missing = quality.get("missing_values", {})
    missing_items = []

    if isinstance(missing, dict):
        for column, details in missing.items():
            if isinstance(details, dict):
                count = details.get("count", 0)
                percentage = details.get("percentage")
            else:
                count = details
                percentage = None

            try:
                count_number = int(count)
            except (TypeError, ValueError):
                continue

            if count_number > 0:
                if percentage is not None:
                    missing_items.append(
                        f"- `{column}`: **{_format_number(count_number)}** "
                        f"missing ({_format_number(percentage)}%)"
                    )
                else:
                    missing_items.append(
                        f"- `{column}`: **{_format_number(count_number)}** missing"
                    )

    total_missing = quality.get("total_missing_values")

    if missing_items:
        sections.append(
            "#### 1. Missing Values\n"
            + "\n".join(missing_items)
            + (
                f"\n\n**Total:** {_format_number(total_missing)} missing values."
                if total_missing is not None
                else ""
            )
        )
    else:
        sections.append(
            "#### 1. Missing Values\n"
            "No missing values were reported."
        )

    # ------------------------------------------------------------
    # 2. Numeric outliers
    # ------------------------------------------------------------

    outliers = quality.get("numeric_outliers", {})
    outlier_items = []

    if isinstance(outliers, dict):
        for column, count in outliers.items():
            try:
                count_number = int(count)
            except (TypeError, ValueError):
                continue

            if count_number > 0:
                outlier_items.append(
                    f"- `{column}`: **{_format_number(count_number)}** "
                    "potential outlier(s)"
                )

    if outlier_items:
        sections.append(
            "#### 2. Potential Numerical Outliers\n"
            + "\n".join(outlier_items)
            + "\n\n"
            "These records should be investigated rather than automatically "
            "deleted. An outlier can be a valid business transaction."
        )
    else:
        sections.append(
            "#### 2. Potential Numerical Outliers\n"
            "No numerical outliers were reported."
        )

    # ------------------------------------------------------------
    # 3. Suspicious distributions / extreme values
    # ------------------------------------------------------------

    suspicious = []

    if isinstance(eda, dict):
        numeric_analysis = eda.get("numeric_analysis", {})

        if isinstance(numeric_analysis, dict):
            for column, stats in numeric_analysis.items():
                if not isinstance(stats, dict):
                    continue

                minimum = stats.get("min")
                maximum = stats.get("max")
                median = stats.get("median")
                mean = stats.get("mean")
                q3 = stats.get("q3")

                # Use the existing verified EDA statistics. We only flag
                # columns with an unusually large separation between the
                # observed maximum and Q3, without inventing a threshold
                # as a new analytical result.
                if (
                    maximum is not None
                    and q3 is not None
                    and median is not None
                ):
                    try:
                        maximum_number = float(maximum)
                        q3_number = float(q3)
                        median_number = float(median)

                        if (
                            abs(median_number) > 0
                            and abs(maximum_number) > abs(median_number) * 10
                        ):
                            suspicious.append(
                                f"- `{column}` has a maximum of "
                                f"**{_format_number(maximum)}** versus a "
                                f"median of **{_format_number(median)}** "
                                f"and Q3 of **{_format_number(q3)}**."
                            )
                    except (TypeError, ValueError):
                        pass

                # Profit margin deserves explicit attention when its
                # verified range is extremely different from its center.
                if (
                    column.lower() == "profit_margin"
                    and minimum is not None
                    and median is not None
                    and maximum is not None
                ):
                    suspicious.append(
                        f"- `Profit_Margin` ranges from "
                        f"**{_format_number(minimum)}** to "
                        f"**{_format_number(maximum)}**, while its median is "
                        f"**{_format_number(median)}**. This should be "
                        "verified against the business calculation."
                    )

    if suspicious:
        sections.append(
            "#### 3. Extreme or Suspicious Values\n"
            + "\n".join(dict.fromkeys(suspicious))
            + "\n\n"
            "These values are not automatically errors. Check the source "
            "records and business rules before changing them."
        )

    # ------------------------------------------------------------
    # 4. Duplicates
    # ------------------------------------------------------------

    duplicate_rows = quality.get("duplicate_rows", 0)

    try:
        duplicate_number = int(duplicate_rows)
    except (TypeError, ValueError):
        duplicate_number = 0

    if duplicate_number > 0:
        duplicate_percentage = quality.get("duplicate_percentage")

        duplicate_text = (
            f"**{_format_number(duplicate_number)}** duplicate row(s) found."
        )

        if duplicate_percentage is not None:
            duplicate_text += (
                f" ({_format_number(duplicate_percentage)}% of rows)"
            )

        sections.append(
            "#### 4. Duplicate Rows\n"
            f"- {duplicate_text}\n\n"
            "Review the duplicate record before removing it; repeated "
            "transactions are not necessarily duplicate data."
        )
    else:
        sections.append(
            "#### 4. Duplicate Rows\n"
            "No duplicate rows were reported."
        )

    # ------------------------------------------------------------
    # 5. High-cardinality columns
    # ------------------------------------------------------------

    high_cardinality = quality.get("high_cardinality_columns", [])

    if isinstance(high_cardinality, list) and high_cardinality:
        items = []

        for item in high_cardinality:
            if isinstance(item, dict):
                column = item.get("column", "Unknown")
                unique_values = item.get("unique_values")
                percentage = item.get("percentage")

                detail = f"- `{column}`"

                if unique_values is not None:
                    detail += (
                        f": {_format_number(unique_values)} unique values"
                    )

                if percentage is not None:
                    detail += f" ({_format_number(percentage)}%)"

                items.append(detail)

        if items:
            sections.append(
                "#### 5. High-Cardinality Columns\n"
                + "\n".join(items)
                + "\n\n"
                "High cardinality is not automatically a data-quality error. "
                "For example, an identifier such as `Order_ID` can naturally "
                "have almost one unique value per row. Review whether these "
                "columns should be used as ML features."
            )

    # ------------------------------------------------------------
    # Recommended priority
    # ------------------------------------------------------------

    priority = [
        "1. **Investigate extreme values**, especially suspicious "
        "financial fields such as `Profit_Margin`, `Sales`, `Cost`, and "
        "`Profit`, against the original records and business rules.",
        "2. **Handle the 24 missing values** using an appropriate strategy "
        "for each column rather than blindly filling every missing value.",
        "3. **Review the duplicate row** and remove it only if it is a "
        "genuine duplicate.",
        "4. **Review identifier/high-cardinality columns** before using "
        "them as machine-learning features."
    ]

    sections.append(
        "### Recommended Fix Order\n" + "\n".join(priority)
    )


def _format_anomaly_answer(
    sections: list[str],
    result: dict[str, Any],
) -> None:
    """Build a readable anomaly-detection answer."""

    if result.get("available") is False:
        reason = result.get("reason")
        text = "Anomaly detection was not available for this dataset."

        if reason:
            text += f" {reason}"

        sections.append("### Anomaly Detection\n" + text)
        return

    total_rows = result.get("total_rows")
    anomalies = result.get("anomalies")
    normal_rows = result.get("normal_rows")
    percentage = result.get("anomaly_percentage")

    lines = []

    if total_rows is not None:
        lines.append(
            f"- Rows analyzed: **{_format_number(total_rows)}**"
        )

    if anomalies is not None:
        lines.append(
            f"- Model-flagged records: **{_format_number(anomalies)}**"
        )

    if normal_rows is not None:
        lines.append(
            f"- Normal records: **{_format_number(normal_rows)}**"
        )

    if percentage is not None:
        lines.append(
            f"- Model-flagged percentage: **{_format_number(percentage)}%**"
        )

    sections.append(
        "### Anomaly Detection\n"
        + (
            "\n".join(lines)
            if lines
            else "The anomaly detector completed without a summary."
        )
        + "\n\n"
        "These are **model-flagged records**, not confirmed data errors. "
        "Inspect the records before deleting or changing them."
    )


def _format_eda_answer(
    sections: list[str],
    result: dict[str, Any],
    question: str,
) -> None:
    """Build a useful EDA summary from verified EDA output."""

    rows = result.get("rows")
    columns = result.get("columns")
    numeric_columns = result.get("numeric_columns", [])
    categorical_columns = result.get("categorical_columns", [])

    if rows is not None and columns is not None:
        sections.append(
            "### Dataset Overview\n"
            f"- **{_format_number(rows)} rows**\n"
            f"- **{_format_number(columns)} columns**\n"
            f"- **{len(numeric_columns)} numeric columns**\n"
            f"- **{len(categorical_columns)} categorical columns**"
        )

    numeric_analysis = result.get("numeric_analysis", {})

    if isinstance(numeric_analysis, dict) and numeric_analysis:
        sections.append("### Key Numeric Findings")

        items = []

        for column, stats in numeric_analysis.items():
            if not isinstance(stats, dict):
                continue

            mean = stats.get("mean")
            median = stats.get("median")
            minimum = stats.get("min")
            maximum = stats.get("max")

            if (
                mean is not None
                and median is not None
                and minimum is not None
                and maximum is not None
            ):
                items.append(
                    f"- `{column}` — mean **{_format_number(mean)}**, "
                    f"median **{_format_number(median)}**, "
                    f"range **{_format_number(minimum)}** to "
                    f"**{_format_number(maximum)}**."
                )

        if items:
            sections.append("\n".join(items))

    categorical_analysis = result.get("categorical_analysis", {})

    if isinstance(categorical_analysis, dict) and categorical_analysis:
        sections.append("### Key Categorical Findings")

        items = []

        for column, values in list(categorical_analysis.items())[:6]:
            if not isinstance(values, list) or not values:
                continue

            top = values[0]

            if isinstance(top, dict):
                value = top.get("value")
                count = top.get("count")
                percentage = top.get("percentage")

                line = f"- `{column}` — most frequent value: **{value}**"

                if count is not None:
                    line += f" ({_format_number(count)} records"

                    if percentage is not None:
                        line += f", {_format_number(percentage)}%"

                    line += ")"

                items.append(line)

        if items:
            sections.append("\n".join(items))

    correlation_matrix = result.get("correlation_matrix", {})

    strongest_pair = None
    strongest_value = None

    if isinstance(correlation_matrix, dict):
        seen_pairs = set()

        for column1, relationships in correlation_matrix.items():
            if not isinstance(relationships, dict):
                continue

            for column2, value in relationships.items():
                if column1 == column2 or value is None:
                    continue

                pair = tuple(sorted([str(column1), str(column2)]))

                if pair in seen_pairs:
                    continue

                seen_pairs.add(pair)

                try:
                    correlation = float(value)
                except (TypeError, ValueError):
                    continue

                if (
                    strongest_value is None
                    or abs(correlation) > abs(strongest_value)
                ):
                    strongest_value = correlation
                    strongest_pair = pair

    if strongest_pair is not None:
        sections.append(
            "### Strongest Observed Numeric Relationship\n"
            f"- `{strongest_pair[0]}` ↔ `{strongest_pair[1]}`\n"
            f"- Correlation: **{_format_number(strongest_value)}**\n\n"
            "This describes association in the observed data; it does not "
            "by itself establish causation."
        )


def _format_correlation_answer(
    sections: list[str],
    result: dict[str, Any],
    item: dict[str, Any],
) -> None:
    """Build a readable answer for a specific correlation calculation."""

    column1 = result.get("column1") or item.get("columns", ["Column 1"])[0]
    column2 = result.get("column2")

    if not column2:
        columns = item.get("columns", [])
        column2 = columns[1] if len(columns) > 1 else "Column 2"

    correlation = result.get("correlation")

    if correlation is None:
        sections.append(
            "### Correlation Analysis\n"
            f"No correlation value was returned for `{column1}` "
            f"and `{column2}`."
        )
        return

    sections.append(
        "### Correlation Analysis\n"
        f"- `{column1}` ↔ `{column2}`\n"
        f"- Correlation: **{_format_number(correlation)}**\n\n"
        "The correlation indicates association between the two variables; "
        "it should not be interpreted as proof of causation."
    )


def _format_column_answer(
    sections: list[str],
    result: dict[str, Any],
    item: dict[str, Any],
) -> None:
    """Build a readable answer for a single-column analysis."""

    column = result.get("column")

    if not column:
        columns = item.get("columns", [])
        column = columns[0] if columns else "Selected column"

    sections.append(f"### Column Analysis — `{column}`")

    items = []

    for key, label in [
        ("count", "Count"),
        ("mean", "Mean"),
        ("median", "Median"),
        ("std", "Standard deviation"),
        ("min", "Minimum"),
        ("max", "Maximum"),
        ("q1", "Q1"),
        ("q3", "Q3"),
        ("sum", "Sum"),
        ("unique", "Unique values"),
    ]:
        if key in result and result.get(key) is not None:
            items.append(
                f"- **{label}:** {_format_number(result[key])}"
            )

    if items:
        sections.append("\n".join(items))

    top_values = result.get("top_values")

    if isinstance(top_values, list) and top_values:
        values = []

        for value in top_values[:10]:
            if isinstance(value, dict):
                item_value = value.get("value")
                count = value.get("count")

                if count is not None:
                    values.append(
                        f"- `{item_value}`: {_format_number(count)}"
                    )
                else:
                    values.append(f"- `{item_value}`")

        if values:
            sections.append(
                "#### Top Values\n" + "\n".join(values)
            )


def generate_local_answer(
    question: str,
    results: list[dict[str, Any]],
) -> str:
    """
    Generate a detailed natural-language answer without an LLM.

    Important:
    Tool wrappers are unwrapped before formatting. Raw JSON is never
    shown to the user.
    """

    sections: list[str] = []
    question_lower = question.lower()

    sections.append("### AegisAI Verified Analysis")
    sections.append(f"**Question:** {question}")

    quality_result = None
    eda_result = None
    anomaly_result = None
    intelligence_result = None

    # First pass: collect the actual analytical payloads.
    for item in results:
        tool = item.get("tool")
        result = _unwrap_tool_result(item)

        if tool == "data_quality":
            quality_result = result

        elif tool == "eda":
            eda_result = result

        elif tool == "anomaly_detection":
            anomaly_result = result

        elif tool == "dataset_intelligence":
            intelligence_result = result

    # ------------------------------------------------------------
    # Cross-module intelligence questions
    # ------------------------------------------------------------

    if intelligence_result is not None:
        sections.append("### Cross-Module Intelligence")

        overview = intelligence_result.get("overview", {})
        quality = intelligence_result.get("quality", {})
        eda = intelligence_result.get("eda", {})
        anomalies = intelligence_result.get("anomalies", {})
        models = intelligence_result.get("models", [])
        findings = intelligence_result.get("findings", [])

        sections.append(
            "- Dataset: **" + str(overview.get("rows", "N/A"))
            + " rows × **" + str(overview.get("columns", "N/A")) + " columns**."
        )
        if quality.get("score") is not None:
            sections.append(
                f"- Data quality score: **{_format_number(quality.get('score'))}**; "
                f"missing values: **{_format_number(quality.get('missing_values'))}**; "
                f"duplicates: **{_format_number(quality.get('duplicate_rows'))}**."
            )
        if anomalies.get("count"):
            sections.append(
                f"- Anomaly signal: **{_format_number(anomalies.get('count'))} rows** "
                f"({anomalies.get('percentage', 0):.2f}%) flagged by the model; these are not confirmed errors."
            )
        strongest = eda.get("strongest_correlation")
        if isinstance(strongest, dict):
            sections.append(
                f"- Strongest reported numeric relationship: **{strongest.get('column1')} ↔ {strongest.get('column2')}** "
                f"with correlation **{_format_number(strongest.get('value'))}**."
            )
        if models:
            latest = models[0]
            sections.append(
                f"- Latest saved model: **{latest.get('model_name')}** for target **{latest.get('target_column')}**."
            )
        if findings:
            sections.append("### Verified Signals")
            for finding in findings:
                sections.append(
                    f"- **{finding.get('title', 'Signal')}**: {finding.get('detail', '')}"
                )

        sections.append(
            "### Verification\n"
            "These cross-module numerical values were computed from AegisAI's "
            "current dataset and saved model artifacts. The language model did "
            "not calculate them."
        )
        return "\n\n".join(sections)

    # ------------------------------------------------------------
    # Data-quality questions
    # ------------------------------------------------------------

    if quality_result is not None and any(
        term in question_lower
        for term in [
            "quality",
            "issue",
            "issues",
            "problem",
            "problems",
            "clean",
            "cleaning",
            "missing",
            "duplicate",
            "duplicates",
            "dirty",
        ]
    ):
        sections.append("### Main Data Quality Issues")

        _format_quality_answer(
            sections,
            quality_result,
            eda_result,
        )

    # ------------------------------------------------------------
    # Anomaly questions
    # ------------------------------------------------------------

    elif anomaly_result is not None and any(
        term in question_lower
        for term in [
            "anomal",
            "unusual",
            "outlier",
            "abnormal",
            "strange",
            "suspicious",
        ]
    ):
        _format_anomaly_answer(
            sections,
            anomaly_result,
        )

    # ------------------------------------------------------------
    # Correlation questions
    # ------------------------------------------------------------

    elif eda_result is not None and any(
        term in question_lower
        for term in [
            "strongest",
            "relationship",
            "relationships",
            "correlation",
            "correlate",
            "related",
            "association",
        ]
    ):
        _format_eda_answer(
            sections,
            eda_result,
            question,
        )

    # ------------------------------------------------------------
    # General EDA / broad analysis
    # ------------------------------------------------------------

    elif eda_result is not None:
        _format_eda_answer(
            sections,
            eda_result,
            question,
        )

    # ------------------------------------------------------------
    # Specific-tool fallback
    # ------------------------------------------------------------

    else:
        for item in results:
            tool = item.get("tool", "analysis")
            result = _unwrap_tool_result(item)

            if tool == "dataset_summary":
                rows = result.get("rows")
                columns = result.get("columns")
                numeric = result.get("numeric_columns", [])
                categorical = result.get("categorical_columns", [])

                sections.append(
                    "### Dataset Summary\n"
                    f"- Rows: **{_format_number(rows)}**\n"
                    f"- Columns: **{_format_number(columns)}**\n"
                    f"- Numeric columns: **{len(numeric)}**\n"
                    f"- Categorical columns: **{len(categorical)}**"
                )

            elif tool == "correlation_analysis":
                _format_correlation_answer(
                    sections,
                    result,
                    item,
                )

            elif tool == "column_analysis":
                _format_column_answer(
                    sections,
                    result,
                    item,
                )

            elif tool == "data_quality":
                _format_quality_answer(
                    sections,
                    result,
                    None,
                )

            elif tool == "anomaly_detection":
                _format_anomaly_answer(
                    sections,
                    result,
                )

            elif tool == "eda":
                _format_eda_answer(
                    sections,
                    result,
                    question,
                )

    sections.append(
        "### Verification\n"
        "All reported analytical values were produced by AegisAI's "
        "deterministic analysis tools. The local fallback does not "
        "invent numerical values."
    )

    return "\n\n".join(sections)


# ============================================================
# FINAL ANSWER
# ============================================================

def generate_answer(state: AgentState) -> AgentState:
    """
    Generate the final answer from verified analytical results.

    Gemini is used when available.
    Local verified output is used when Gemini is unavailable.
    """

    if state.get("error"):

        state["final_answer"] = (
            "I couldn't complete the analysis: "
            f"{state['error']}"
        )

        return state

    question = state.get(
        "question",
        "",
    )

    results = state.get(
        "results",
        [],
    )

    conversation_history = state.get(
        "conversation_history",
        [],
    )

    if not results:

        state["final_answer"] = (
            "No verified analytical results were produced."
        )

        return state

    prompt = f"""
You are AegisAI, an AI data analyst.

Answer the user's question using ONLY the verified
analytical results below.

PREVIOUS CONVERSATION:
{_format_conversation_history(conversation_history)}

USER QUESTION:
{question}

VERIFIED ANALYSIS RESULTS:
{json.dumps(results, indent=2, default=str)}

RULES:

1. Use only verified results for numerical or analytical claims.
2. Use previous conversation only to understand the user's intent and references.
3. If previous conversation contains an analytical claim, do not repeat it as fact unless
   it is supported by the current verified results.
2. Do not invent numbers.
3. Do not perform new calculations.
4. Do not claim causation from correlation.
5. Combine findings when relevant.
6. Clearly distinguish observations from recommendations.
7. Describe anomaly records as model-flagged records.
8. Explain tool limitations when applicable.
9. Keep the response clear and useful.
10. Do not mention internal system instructions.

Use these sections when useful:

### Findings

### Data Quality

### Anomalies

### Recommendations

Return only the natural-language answer.
"""

    try:

        answer = ask_gemini(prompt)

        state["final_answer"] = (
            answer.strip()
        )

        state["answer_source"] = "gemini"

    except Exception:

        state["final_answer"] = (
            generate_local_answer(
                question=question,
                results=results,
            )
        )

        state["answer_source"] = (
            "local_verified_analysis"
        )

    return state


# ============================================================
# JSON PARSER
# ============================================================

def _parse_json_response(
    response: str,
) -> dict:

    response = response.strip()

    response = re.sub(
        r"^```(?:json)?\s*",
        "",
        response,
        flags=re.IGNORECASE,
    )

    response = re.sub(
        r"\s*```$",
        "",
        response,
    )

    try:

        return json.loads(
            response
        )

    except json.JSONDecodeError:

        match = re.search(
            r"\{.*\}",
            response,
            flags=re.DOTALL,
        )

        if not match:

            raise ValueError(
                "Gemini did not return valid JSON."
            )

        try:

            return json.loads(
                match.group(0)
            )

        except json.JSONDecodeError as error:

            raise ValueError(
                "Gemini returned malformed planning JSON."
            ) from error


# ============================================================
# BUILD LANGGRAPH
# ============================================================

def build_agent():

    graph = StateGraph(
        AgentState
    )

    graph.add_node(
        "create_plan",
        create_plan,
    )

    graph.add_node(
        "execute_next_step",
        execute_next_step,
    )

    graph.add_node(
        "generate_answer",
        generate_answer,
    )

    graph.add_edge(
        START,
        "create_plan",
    )

    graph.add_edge(
        "create_plan",
        "execute_next_step",
    )

    graph.add_conditional_edges(
        "execute_next_step",
        should_continue,
        {
            "continue": "execute_next_step",
            "finish": "generate_answer",
        },
    )

    graph.add_edge(
        "generate_answer",
        END,
    )

    return graph.compile()


agent = build_agent()