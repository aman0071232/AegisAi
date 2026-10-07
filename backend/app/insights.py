import json

from app.gemini import ask_gemini


def generate_dataset_insights(
    profile: dict,
    quality: dict,
    eda: dict,
    anomalies: dict
) -> str:

    analysis_data = {
        "profile": profile,
        "quality": quality,
        "eda": eda,
        "anomalies": anomalies
    }

    prompt = f"""
You are the AI analysis assistant inside AegisAI.

Your job is to explain verified dataset analysis results to the user.

IMPORTANT RULES:
1. Use ONLY the information provided in the analysis data below.
2. Do NOT invent numbers, trends, correlations, causes, or business conclusions.
3. Do NOT calculate new statistics.
4. If a piece of information is unavailable, explicitly say that it is unavailable.
5. Clearly distinguish observations from recommendations.
6. Keep the explanation concise but useful.
7. Do not claim that correlation proves causation.
8. Mention important data-quality problems before making analytical observations.

Structure your response using these sections:

## Dataset Overview
Briefly describe the dataset using only verified information.

## Data Quality Findings
Explain missing values, duplicates, constant columns, high-cardinality columns,
and other quality issues that are actually present.

## Analytical Findings
Explain meaningful observations from the supplied numeric and categorical analysis.

## Anomaly Findings
Explain the anomaly-detection result. If anomaly detection was unavailable,
clearly explain why.

## Recommended Next Steps
Give practical recommendations based only on the detected issues.

Do not use markdown tables.

Verified analysis data:

{json.dumps(analysis_data, indent=2, default=str)}
"""

    return ask_gemini(prompt)