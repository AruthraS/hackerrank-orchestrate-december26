
from pathlib import Path

from models.usage_tracker import UsageTracker
from schemas.usage import UsageRecord


def format_cost(value: float | None) -> str:

    if value is None:
        return "Unknown"

    return f"${value:.8f}"


def generate_usage_report(
    records: list[UsageRecord],
    output_path: Path,
    run_id: str,
) -> Path:

    # Exclude records from other execution runs.
    records = [
        record
        for record in records
        if record.run_id == run_id
    ]

    summary = UsageTracker.summarize(records)

    by_model = UsageTracker.group_by(
        records,
        "model",
    )

    by_case = UsageTracker.group_by(
        records,
        "case_id",
    )

    by_task = UsageTracker.group_by(
        records,
        "task",
    )

    lines = [
        "# Model Usage Report",
        "",
        f"Run ID: `{run_id}`",
        "",
        "## Overall Usage",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Unique cases | {summary.unique_cases} |",
        f"| API calls | {summary.api_calls} |",
        f"| Successful calls | {summary.successful_calls} |",
        f"| Failed calls | {summary.failed_calls} |",
        f"| Retry calls | {summary.retry_calls} |",
        f"| Local cache hits | {summary.cache_hits} |",
        f"| Input tokens | {summary.input_tokens} |",
        f"| Output tokens | {summary.output_tokens} |",
        f"| Reasoning tokens | {summary.reasoning_tokens} |",
        f"| Cached input tokens | {summary.cached_input_tokens} |",
        f"| Tool-use tokens | {summary.tool_use_tokens} |",
        f"| Total reported tokens | {summary.total_tokens} |",
        f"| Missing usage calls | {summary.missing_usage_calls} |",
        f"| Unknown cost calls | {summary.unknown_cost_calls} |",
        f"| Known estimated cost | {format_cost(summary.known_cost_usd)} |",
        f"| Estimated total cost | {format_cost(summary.estimated_total_cost_usd)} |",
        f"| Average API latency | {summary.average_latency_ms:.2f} ms |",
        "",
        "## Average Usage Per Case",
        "",
    ]

    if summary.unique_cases > 0:

        count = summary.unique_cases

        lines.extend([
            f"- API calls: {summary.api_calls / count:.2f}",
            f"- Input tokens: {summary.input_tokens / count:.2f}",
            f"- Output tokens: {summary.output_tokens / count:.2f}",
            f"- Total tokens: {summary.total_tokens / count:.2f}",
        ])

        average_cost = (
            summary.estimated_total_cost_usd / count
            if summary.estimated_total_cost_usd is not None
            else None
        )

        lines.append(
            f"- Estimated cost: {format_cost(average_cost)}"
        )

    else:

        lines.append("No cases recorded.")

    def append_group_table(title, groups):

        lines.extend([
            "",
            f"## {title}",
            "",
            "| Group | API calls | Failed | Cache hits | Input | Output | Reasoning | Cached input | Total tokens | Estimated cost |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])

        for name, item in groups.items():

            lines.append(
                f"| {name} "
                f"| {item.api_calls} "
                f"| {item.failed_calls} "
                f"| {item.cache_hits} "
                f"| {item.input_tokens} "
                f"| {item.output_tokens} "
                f"| {item.reasoning_tokens} "
                f"| {item.cached_input_tokens} "
                f"| {item.total_tokens} "
                f"| {format_cost(item.estimated_total_cost_usd)} |"
            )

    append_group_table(
        "Usage by Model",
        by_model,
    )

    append_group_table(
        "Usage by Task",
        by_task,
    )

    append_group_table(
        "Usage by Case",
        by_case,
    )

    lines.extend([
        "",
        "## Accounting Notes",
        "",
        "- Token counts are obtained from provider usage metadata.",
        "- Cached input tokens are a subset of input tokens.",
        "- Local cache hits incur no new model API token usage.",
        "- Missing usage metadata is not evidence of zero consumption.",
        "- Costs are estimates based on configured pricing.",
        "- Unknown costs are not treated as zero.",
        "- Provider-reported total tokens are preserved.",
        "",
    ])

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return output_path
