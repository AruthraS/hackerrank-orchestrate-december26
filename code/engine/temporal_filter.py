
from datetime import date


class TemporalFilter:

    @staticmethod
    def parse_date(value: str | date) -> date:

        if isinstance(value, date):
            return value

        return date.fromisoformat(value)

    @classmethod
    def is_available(
        cls,
        reported_on: str | date,
        as_of: str | date,
    ) -> bool:

        return (
            cls.parse_date(reported_on)
            <= cls.parse_date(as_of)
        )

    @classmethod
    def filter_reports(
        cls,
        reports: list[dict],
        as_of: str | date,
        date_field: str = "reported_on",
    ) -> list[dict]:

        return [
            report
            for report in reports
            if report.get(date_field) is not None
            and cls.is_available(
                report[date_field],
                as_of,
            )
        ]

    @classmethod
    def latest_reports(
        cls,
        reports: list[dict],
        as_of: str | date,
        group_fields: tuple[str, ...],
    ) -> list[dict]:

        available = cls.filter_reports(
            reports,
            as_of,
        )

        latest = {}

        for report in available:

            key = tuple(
                report[field]
                for field in group_fields
            )

            previous = latest.get(key)

            if (
                previous is None
                or cls.parse_date(report["reported_on"])
                > cls.parse_date(previous["reported_on"])
            ):
                latest[key] = report

        return list(latest.values())

    @classmethod
    def settles_before_deadline(
        cls,
        settles_on: str | date | None,
        deadline: str | date,
    ) -> bool | None:

        if settles_on is None:
            return None

        return (
            cls.parse_date(settles_on)
            <= cls.parse_date(deadline)
        )
