
from engine.temporal_filter import TemporalFilter


temporal = TemporalFilter()


def test_report_before_cutoff():
    assert temporal.is_available(
        "2026-06-03", "2026-06-05"
    )


def test_report_on_cutoff():
    assert temporal.is_available(
        "2026-06-05", "2026-06-05"
    )


def test_report_after_cutoff():
    assert not temporal.is_available(
        "2026-06-08", "2026-06-05"
    )


def test_filter_reports():

    reports = [
        {"reported_on": "2026-06-03"},
        {"reported_on": "2026-06-05"},
        {"reported_on": "2026-06-08"},
    ]

    result = temporal.filter_reports(
        reports,
        "2026-06-05",
    )

    assert len(result) == 2


def test_latest_snapshot():

    reports = [
        {
            "delivery_id": "delivery_01",
            "event": "order",
            "reported_on": "2026-06-01",
            "count": None,
        },
        {
            "delivery_id": "delivery_01",
            "event": "order",
            "reported_on": "2026-06-04",
            "count": 12,
        },
        {
            "delivery_id": "delivery_01",
            "event": "order",
            "reported_on": "2026-06-08",
            "count": 20,
        },
    ]

    result = temporal.latest_reports(
        reports,
        "2026-06-05",
        ("delivery_id", "event"),
    )

    assert len(result) == 1
    assert result[0]["count"] == 12


def test_settlement_after_deadline():

    assert temporal.settles_before_deadline(
        "2026-06-08",
        "2026-06-07",
    ) is False
