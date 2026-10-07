from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.anomaly import detect_anomalies
from app.eda import analyze_eda
from app.gemini import ask_gemini
from app.profiler import load_dataset, profile_dataset
from app.quality import analyze_data_quality


REPORT_DIR = Path("uploads") / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_number(value: Any, decimals: int = 2) -> str:
    number = _safe_float(value)
    if number is None:
        return str(value) if value is not None else "—"
    if abs(number) >= 1000:
        return f"{number:,.{decimals}f}"
    return f"{number:.{decimals}f}"


def _strongest_correlation(correlation_matrix: dict[str, Any]) -> dict[str, Any] | None:
    strongest: dict[str, Any] | None = None

    for column1, relationships in correlation_matrix.items():
        if not isinstance(relationships, dict):
            continue

        for column2, raw_value in relationships.items():
            if column1 == column2:
                continue

            value = _safe_float(raw_value)
            if value is None:
                continue

            if strongest is None or abs(value) > abs(strongest["value"]):
                strongest = {
                    "column1": column1,
                    "column2": column2,
                    "value": value,
                }

    return strongest


def _build_local_summary(
    profile: dict[str, Any],
    quality: dict[str, Any],
    eda: dict[str, Any],
    anomalies: dict[str, Any],
) -> str:
    rows = profile.get("rows", eda.get("rows", 0))
    columns = profile.get("columns", eda.get("columns", 0))
    numeric = eda.get("numeric_columns", [])
    categorical = eda.get("categorical_columns", [])
    missing = quality.get("total_missing_values", quality.get("missing_values", 0))
    duplicates = quality.get("duplicate_rows", 0)
    quality_score = quality.get("quality_score")

    strongest = _strongest_correlation(
        eda.get("correlation_matrix", {})
    )

    anomaly_available = anomalies.get("available", False)
    anomaly_count = anomalies.get("anomalies", 0)
    anomaly_percentage = anomalies.get("anomaly_percentage", 0)

    lines = [
        f"The dataset contains {rows} rows and {columns} columns, "
        f"including {len(numeric)} numeric and {len(categorical)} categorical fields."
    ]

    if quality_score is not None:
        lines.append(f"The computed data-quality score is {quality_score}%.")

    lines.append(
        f"The quality analysis found {missing} missing values and "
        f"{duplicates} duplicate rows."
    )

    if strongest:
        lines.append(
            f"The strongest observed correlation is between "
            f"{strongest['column1']} and {strongest['column2']} "
            f"({strongest['value']:.4f})."
        )

    if anomaly_available:
        lines.append(
            f"Isolation Forest flagged {anomaly_count} records "
            f"({anomaly_percentage}%) as potential anomalies for investigation."
        )
    else:
        lines.append("Anomaly detection was not available for this dataset.")

    return " ".join(lines)


def _build_verified_payload(
    dataset_id: int,
    dataset_name: str,
    profile: dict[str, Any],
    quality: dict[str, Any],
    eda: dict[str, Any],
    anomalies: dict[str, Any],
) -> dict[str, Any]:
    strongest = _strongest_correlation(
        eda.get("correlation_matrix", {})
    )

    numeric_analysis = eda.get("numeric_analysis", {})
    top_numeric: list[dict[str, Any]] = []
    for column, stats in list(numeric_analysis.items())[:10]:
        top_numeric.append(
            {
                "column": column,
                "mean": stats.get("mean"),
                "median": stats.get("median"),
                "min": stats.get("min"),
                "max": stats.get("max"),
                "std": stats.get("std"),
            }
        )

    high_cardinality = quality.get("high_cardinality_columns", [])
    constant_columns = quality.get("constant_columns", [])

    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "overview": {
            "rows": profile.get("rows", eda.get("rows", 0)),
            "columns": profile.get("columns", eda.get("columns", 0)),
            "numeric_columns": eda.get("numeric_columns", []),
            "categorical_columns": eda.get("categorical_columns", []),
        },
        "quality": {
            "score": quality.get("quality_score"),
            "missing_values": quality.get(
                "total_missing_values",
                quality.get("missing_values", 0),
            ),
            "duplicate_rows": quality.get("duplicate_rows", 0),
            "constant_columns": constant_columns,
            "high_cardinality_columns": high_cardinality,
        },
        "statistics": {
            "numeric": top_numeric,
            "strongest_correlation": strongest,
        },
        "anomalies": {
            "available": anomalies.get("available", False),
            "count": anomalies.get("anomalies", 0),
            "normal_rows": anomalies.get("normal_rows"),
            "percentage": anomalies.get("anomaly_percentage", 0),
            "message": anomalies.get("message"),
        },
    }


def _build_gemini_summary(payload: dict[str, Any]) -> tuple[str, str]:
    """Explain verified facts with Gemini, falling back to deterministic text."""
    local_summary = _build_local_summary(
        payload["overview"],
        payload["quality"],
        {"numeric_columns": payload["overview"]["numeric_columns"],
         "categorical_columns": payload["overview"]["categorical_columns"],
         "correlation_matrix": {}},
        payload["anomalies"],
    )

    prompt = f"""
You are writing an executive summary for a data-analysis report.
Use ONLY the verified facts below. Do not invent numbers, causes, trends, or recommendations.
If the evidence is insufficient, say so explicitly.

Dataset: {payload['dataset_name']}
Rows: {payload['overview']['rows']}
Columns: {payload['overview']['columns']}
Numeric columns: {payload['overview']['numeric_columns']}
Categorical columns: {payload['overview']['categorical_columns']}
Quality score: {payload['quality']['score']}
Missing values: {payload['quality']['missing_values']}
Duplicate rows: {payload['quality']['duplicate_rows']}
Strongest correlation: {payload['statistics']['strongest_correlation']}
Anomaly detection: {payload['anomalies']}

Write a concise executive summary in 3 short paragraphs. Keep every numerical fact exactly grounded in the supplied evidence.
""".strip()

    try:
        return ask_gemini(prompt), "gemini"
    except RuntimeError:
        return local_summary, "local_verified_analysis"


def generate_dataset_report(
    dataset_id: int,
    dataset_name: str,
    file_path: str,
) -> dict[str, Any]:
    """Generate a verified analysis payload and a downloadable PDF report."""
    profile = profile_dataset(file_path)
    df = load_dataset(file_path)
    quality = analyze_data_quality(df)
    eda = analyze_eda(file_path)
    anomalies = detect_anomalies(file_path)

    payload = _build_verified_payload(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        profile=profile,
        quality=quality,
        eda=eda,
        anomalies=anomalies,
    )

    executive_summary, summary_source = _build_gemini_summary(payload)
    payload["executive_summary"] = executive_summary
    payload["summary_source"] = summary_source

    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in dataset_name
    ).strip("_") or f"dataset_{dataset_id}"

    pdf_path = REPORT_DIR / f"{safe_name}_{dataset_id}_report.pdf"
    _write_pdf(payload, pdf_path)

    payload["pdf_file"] = pdf_path.name
    payload["download_url"] = f"/datasets/{dataset_id}/report/download"

    return payload


def _write_pdf(payload: dict[str, Any], output_path: Path) -> None:
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=30,
        textColor=colors.HexColor("#173B32"),
        spaceAfter=8,
    )
    section = ParagraphStyle(
        "ReportSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#173B32"),
        spaceBefore=14,
        spaceAfter=7,
    )
    body = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#111713"),
        spaceAfter=7,
    )
    small = ParagraphStyle(
        "ReportSmall",
        parent=body,
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#5C635E"),
    )

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title=f"AegisAI Data Report — {payload['dataset_name']}",
        author="AegisAI",
    )

    story: list[Any] = []
    story.append(Paragraph("AegisAI", title))
    story.append(
        Paragraph(
            f"Automated Data Intelligence Report · {payload['dataset_name']}",
            section,
        )
    )
    story.append(
        Paragraph(
            f"Generated {payload['generated_at']} · Dataset #{payload['dataset_id']}",
            small,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("Executive Summary", section))
    for paragraph in payload["executive_summary"].split("\n\n"):
        story.append(Paragraph(paragraph.strip(), body))

    story.append(Paragraph("Dataset Overview", section))
    overview = payload["overview"]
    overview_table = Table(
        [
            ["Metric", "Value"],
            ["Rows", _format_number(overview["rows"], 0)],
            ["Columns", _format_number(overview["columns"], 0)],
            ["Numeric columns", str(len(overview["numeric_columns"]))],
            ["Categorical columns", str(len(overview["categorical_columns"]))],
        ],
        colWidths=[65 * mm, 90 * mm],
    )
    overview_table.setStyle(_table_style())
    story.append(overview_table)

    story.append(Paragraph("Data Quality", section))
    quality = payload["quality"]
    quality_table = Table(
        [
            ["Metric", "Value"],
            ["Quality score", f"{quality['score']}%" if quality["score"] is not None else "—"],
            ["Missing values", str(quality["missing_values"])],
            ["Duplicate rows", str(quality["duplicate_rows"])],
            ["Constant columns", str(len(quality["constant_columns"]))],
            ["High-cardinality columns", str(len(quality["high_cardinality_columns"]))],
        ],
        colWidths=[65 * mm, 90 * mm],
    )
    quality_table.setStyle(_table_style())
    story.append(quality_table)

    if quality["high_cardinality_columns"]:
        story.append(Spacer(1, 6))
        story.append(Paragraph("High-cardinality fields should be reviewed before modeling, especially identifier-like columns.", small))

    story.append(Paragraph("Statistical Findings", section))
    stats = payload["statistics"]
    numeric_rows = [["Column", "Mean", "Median", "Min", "Max"]]
    for item in stats["numeric"]:
        numeric_rows.append([
            str(item["column"]),
            _format_number(item["mean"]),
            _format_number(item["median"]),
            _format_number(item["min"]),
            _format_number(item["max"]),
        ])
    if len(numeric_rows) > 1:
        numeric_table = Table(
            numeric_rows,
            colWidths=[42 * mm, 28 * mm, 28 * mm, 28 * mm, 28 * mm],
            repeatRows=1,
        )
        numeric_table.setStyle(_table_style())
        story.append(numeric_table)

    strongest = stats["strongest_correlation"]
    if strongest:
        story.append(Spacer(1, 8))
        story.append(
            Paragraph(
                f"Strongest observed correlation: <b>{strongest['column1']}</b> and "
                f"<b>{strongest['column2']}</b> with correlation "
                f"<b>{strongest['value']:.4f}</b>.",
                body,
            )
        )

    story.append(Paragraph("Anomaly Intelligence", section))
    anomaly = payload["anomalies"]
    if anomaly["available"]:
        story.append(
            Paragraph(
                f"Isolation Forest flagged <b>{anomaly['count']}</b> records "
                f"({anomaly['percentage']}%) as potential anomalies. "
                "These records are model flags and should be investigated before being treated as data errors.",
                body,
            )
        )
    else:
        story.append(
            Paragraph(
                anomaly.get("message") or "Anomaly detection was unavailable for this dataset.",
                body,
            )
        )

    story.append(Paragraph("Recommended Next Steps", section))
    recommendations: list[str] = []
    if quality["missing_values"]:
        recommendations.append("Review and handle missing values before sensitive modeling workflows.")
    if quality["duplicate_rows"]:
        recommendations.append("Review duplicate records and confirm whether they represent valid repeated observations.")
    if quality["high_cardinality_columns"]:
        recommendations.append("Review high-cardinality fields and identifier-like columns before model training.")
    if anomaly["available"] and anomaly["count"]:
        recommendations.append("Investigate model-flagged anomaly records before removing or changing them.")
    if not recommendations:
        recommendations.append("Continue with deeper exploratory analysis, modeling, and scenario testing.")

    for item in recommendations:
        story.append(Paragraph(f"• {item}", body))

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Grounding note: numerical findings in this report are computed by AegisAI's local analysis engines. "
            f"The executive summary source is <b>{payload['summary_source']}</b>.",
            small,
        )
    )

    document.build(story)


def _table_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173B32")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D7D9D3")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8F6F0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ])
