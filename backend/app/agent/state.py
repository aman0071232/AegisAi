from typing import Any, TypedDict


class AgentMessage(TypedDict, total=False):
    """
    One message stored in the AegisAI analyst conversation.
    """

    role: str
    content: str


class AgentState(TypedDict, total=False):
    # ============================================================
    # DATASET CONTEXT
    # ============================================================

    dataset_id: int
    file_path: str

    # ============================================================
    # CONVERSATION CONTEXT
    # ============================================================

    conversation_id: str

    conversation_history: list[AgentMessage]

    question: str

    # ============================================================
    # CURRENT AGENT EXECUTION
    # ============================================================

    tool_name: str
    tool_input: dict[str, Any]
    tool_result: dict[str, Any] | str

    plan: list[dict[str, Any]]
    current_step: int

    results: list[dict[str, Any]]

    # ============================================================
    # AGENT METADATA
    # ============================================================

    planner: str
    answer_source: str

    # ============================================================
    # FINAL RESPONSE
    # ============================================================

    final_answer: str

    # ============================================================
    # ERROR STATE
    # ============================================================

    error: str