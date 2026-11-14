
from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.gemini import ask_gemini


router = APIRouter(
    prefix="/datasets",
    tags=["Decision Intelligence"],
)


# ---------------------------------------------------------
# REQUEST MODEL
# ---------------------------------------------------------

class DecisionParseRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    baseline_features: dict[str, Any] = Field(
        default_factory=dict,
    )


# ---------------------------------------------------------
# FEATURE UTILITIES
# ---------------------------------------------------------

def normalize_name(value: str) -> str:
    """Normalize a feature name for matching."""

    return re.sub(
        r"[^a-z0-9]+",
        "",
        value.lower(),
    )


def numeric_value(value: Any) -> float | None:
    """Convert a value to a finite number."""

    if isinstance(value, bool):
        return None

    try:
        number = float(value)

        if number != number:
            return None

        if number in (float("inf"), float("-inf")):
            return None

        return number

    except (TypeError, ValueError):
        return None


def match_feature(
    supplied_name: str,
    available_features: list[str],
) -> str | None:
    """Match a supplied name to an actual dataset feature."""

    normalized = normalize_name(supplied_name)

    for feature in available_features:
        if normalize_name(feature) == normalized:
            return feature

    return None


def calculate_new_value(
    old_value: Any,
    percentage: float,
) -> float | None:
    """Calculate a percentage-based scenario value."""

    old_number = numeric_value(old_value)

    if old_number is None:
        return None

    return old_number * (1 + percentage / 100)


# ---------------------------------------------------------
# RESPONSE VALIDATION
# ---------------------------------------------------------

def validate_changes(
    raw_changes: Any,
    baseline_features: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Validate parsed changes against the exact editable
    features supplied by the frontend.
    """

    if not isinstance(raw_changes, list):
        return []

    available_features = list(
        baseline_features.keys()
    )

    validated = []
    used_features = set()

    for item in raw_changes:

        if not isinstance(item, dict):
            continue

        supplied_feature = str(
            item.get("feature", "")
        ).strip()

        feature = match_feature(
            supplied_feature,
            available_features,
        )

        if not feature or feature in used_features:
            continue

        operation = item.get("operation")

        if operation == "percentage":

            old_value = baseline_features.get(feature)

            old_number = numeric_value(old_value)

            percentage = numeric_value(
                item.get("change_percent")
            )

            if old_number is None or percentage is None:
                continue

            if percentage < -100 or percentage > 1000:
                continue

            new_value = calculate_new_value(
                old_value,
                percentage,
            )

            if new_value is None:
                continue

            validated.append({
                "feature": feature,
                "operation": "percentage",
                "change_percent": percentage,
                "old_value": old_value,
                "new_value": round(new_value, 8),
            })

        elif operation == "set":

            new_value = item.get("new_value")

            if new_value is None:
                continue

            # Numeric baseline features must receive
            # numeric values.
            old_number = numeric_value(
                baseline_features.get(feature)
            )

            if old_number is not None:
                parsed_value = numeric_value(new_value)

                if parsed_value is None:
                    continue

                new_value = parsed_value

            validated.append({
                "feature": feature,
                "operation": "set",
                "change_percent": None,
                "old_value": baseline_features.get(feature),
                "new_value": new_value,
            })

        else:
            continue

        used_features.add(feature)

    return validated


# ---------------------------------------------------------
# LOCAL SCENARIO PARSER
# ---------------------------------------------------------

def local_parse(
    question: str,
    baseline_features: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Parse simple percentage and direct-value changes
    without depending on an external AI service.
    """

    available_features = sorted(
        baseline_features.keys(),
        key=len,
        reverse=True,
    )

    changes = []

    for feature in available_features:

        old_value = baseline_features.get(feature)

        feature_pattern = re.escape(
            feature.replace("_", " ")
        )

        feature_pattern = feature_pattern.replace(
            r"\ ",
            r"[\s_-]+",
        )

        # -------------------------------------------------
        # Percentage changes:
        # increase units by 20%
        # reduce discount by 5%
        # decrease units by 10 percent
        # -------------------------------------------------

        percentage_pattern = re.compile(
            r"\b"
            r"(increase|raise|boost|grow|"
            r"decrease|reduce|lower|cut)"
            r"\s+"
            + feature_pattern
            + r"\s+by\s+"
            r"(-?\d+(?:\.\d+)?)"
            r"\s*(?:%|percent(?:age)?)"
            r"\b",
            re.IGNORECASE,
        )

        percentage_match = percentage_pattern.search(
            question
        )

        if percentage_match:

            if numeric_value(old_value) is None:
                continue

            action = percentage_match.group(1).lower()

            percentage = float(
                percentage_match.group(2)
            )

            if action in (
                "decrease",
                "reduce",
                "lower",
                "cut",
            ):
                percentage = -abs(percentage)
            else:
                percentage = abs(percentage)

            if percentage < -100 or percentage > 1000:
                continue

            new_value = calculate_new_value(
                old_value,
                percentage,
            )

            if new_value is None:
                continue

            changes.append({
                "feature": feature,
                "operation": "percentage",
                "change_percent": percentage,
                "old_value": old_value,
                "new_value": round(new_value, 8),
            })

            continue

        # -------------------------------------------------
        # Direct values:
        # set unit price to 500
        # increase discount to 5%
        # set units to 20
        # -------------------------------------------------

        direct_pattern = re.compile(
            r"\b"
            r"(?:set|change|make|increase|raise|"
            r"reduce|decrease|lower)"
            r"\s+"
            + feature_pattern
            + r"\s+to\s+"
            r"(-?\d+(?:\.\d+)?)"
            r"\s*(%)?",
            re.IGNORECASE,
        )

        direct_match = direct_pattern.search(
            question
        )

        if direct_match:

            value = float(
                direct_match.group(1)
            )

            # Percentages are stored as their numeric
            # value. For example, 5% becomes 5.
            if direct_match.group(2):
                value = value

            if numeric_value(old_value) is not None:
                new_value = value
            else:
                # Do not invent categorical values.
                continue

            changes.append({
                "feature": feature,
                "operation": "set",
                "change_percent": None,
                "old_value": old_value,
                "new_value": new_value,
            })

    return changes


# ---------------------------------------------------------
# GEMINI SCENARIO PARSER
# ---------------------------------------------------------

def gemini_parse(
    question: str,
    baseline_features: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Ask Gemini to extract structured scenario changes.

    Gemini only interprets the request. It never
    calculates or supplies the final ML prediction.
    """

    feature_names = list(
        baseline_features.keys()
    )

    prompt = f"""
You are the natural-language scenario parser for AegisAI.

Extract only the feature changes explicitly requested
by the user.

AVAILABLE FEATURES AND BASELINE VALUES:
{json.dumps(baseline_features, default=str)}

USER SCENARIO:
{question}

RULES:

1. Only use feature names from the available feature list.
2. Never invent feature names.
3. Never invent changes that the user did not request.
4. For "increase X by 20%", use:
   operation = "percentage"
   change_percent = 20

5. For "reduce X by 5%", use:
   operation = "percentage"
   change_percent = -5

6. For "set X to 500", use:
   operation = "set"
   new_value = 500

7. For "reduce X to 5%", use:
   operation = "set"
   new_value = 5

8. Only extract numeric percentage changes and direct
   numeric values in this implementation.

9. Do not return predictions or recommendations.

Return ONLY valid JSON in this format:

{{
  "changes": [
    {{
      "feature": "Units",
      "operation": "percentage",
      "change_percent": 20
    }},
    {{
      "feature": "Unit_Price",
      "operation": "set",
      "new_value": 500
    }}
  ]
}}

If no supported change exists, return:

{{
  "changes": []
}}

AVAILABLE FEATURE NAMES:
{json.dumps(feature_names)}
"""

    response = ask_gemini(prompt)

    # Handle accidental Markdown code fences.
    cleaned = response.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    parsed = json.loads(cleaned)

    if not isinstance(parsed, dict):
        return []

    return parsed.get("changes", [])


# ---------------------------------------------------------
# MAIN PARSING FUNCTION
# ---------------------------------------------------------

def parse_scenario(
    question: str,
    baseline_features: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:

    if not baseline_features:
        raise HTTPException(
            status_code=400,
            detail="No editable baseline features were supplied.",
        )

    # Gemini is preferred when available.
    try:

        gemini_changes = gemini_parse(
            question,
            baseline_features,
        )

        validated = validate_changes(
            gemini_changes,
            baseline_features,
        )

        if validated:
            return validated, "gemini_structured"

    except Exception:
        # Gemini quota, network, response or parsing errors
        # must not prevent local scenario interpretation.
        pass

    # Deterministic local fallback.
    local_changes = local_parse(
        question,
        baseline_features,
    )

    validated_local = validate_changes(
        local_changes,
        baseline_features,
    )

    return validated_local, "local"


# ---------------------------------------------------------
# API ENDPOINT
# ---------------------------------------------------------

@router.post("/{dataset_id}/decision/parse")
def parse_decision_scenario(
    dataset_id: int,
    request: DecisionParseRequest,
):
    """
    Parse a natural-language business scenario.

    Endpoint:
    POST /datasets/{dataset_id}/decision/parse

    Returns the response expected by the AegisAI
    Decision Simulator frontend.
    """

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a scenario description.",
        )

    if not request.baseline_features:
        raise HTTPException(
            status_code=400,
            detail="Baseline features are required.",
        )

    changes, parser = parse_scenario(
        request.question.strip(),
        request.baseline_features,
    )

    if not changes:
        return {
            "dataset_id": dataset_id,
            "changes": [],
            "parser": parser,
            "message": (
                "No supported feature changes were detected. "
                "Try: increase units by 20% or set unit price to 500."
            ),
        }

    return {
        "dataset_id": dataset_id,
        "changes": changes,
        "parser": parser,
        "message": (
            f"Successfully identified {len(changes)} "
            "scenario change(s)."
        ),
    }
