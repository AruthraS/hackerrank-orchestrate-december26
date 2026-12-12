
from data.database import Database, db


class Repository:

    def __init__(self, database: Database = db):
        self.db = database

    def get_scopes(self, case_id: str) -> list[dict]:
        return self.db.query("""
            SELECT *
            FROM case_scopes.case_scopes
            WHERE case_id = ?
        """, (case_id,))

    def get_ads(self, campaign_id: str) -> list[dict]:
        return self.db.query("""
            SELECT *
            FROM ads.ads
            WHERE campaign_id = ?
        """, (campaign_id,))

    def get_ad(self, ad_id: str) -> dict | None:
        rows = self.db.query("""
            SELECT *
            FROM ads.ads
            WHERE ad_id = ?
        """, (ad_id,))

        return rows[0] if rows else None

    def get_deliveries(
        self,
        case_id: str,
        as_of: str,
    ) -> list[dict]:

        return self.db.query("""
            SELECT d.*, a.ad_source, a.brand
            FROM delivery_report.delivery_report d
            JOIN case_scopes.case_scopes s
                ON d.scope_id = s.scope_id
            JOIN ads.ads a
                ON d.ad_id = a.ad_id
            WHERE s.case_id = ?
              AND d.delivery_date <= ?
        """, (case_id, as_of))

    def get_ad_limits(
        self,
        case_id: str,
        as_of: str,
    ) -> list[dict]:

        return self.db.query("""
            SELECT l.*
            FROM ad_limits.ad_limits l
            JOIN case_scopes.case_scopes s
                ON l.scope_id = s.scope_id
            WHERE s.case_id = ?
              AND l.reported_on <= ?
              AND l.effective_on <= ?
            ORDER BY l.effective_on DESC,
                     l.reported_on DESC
        """, (case_id, as_of, as_of))

    def get_outcomes(
        self,
        delivery_id: str,
        as_of: str,
    ) -> list[dict]:

        return self.db.query("""
            WITH ranked AS (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY delivery_id, event
                        ORDER BY reported_on DESC
                    ) AS rn
                FROM outcome_reports.outcome_reports
                WHERE delivery_id = ?
                  AND reported_on <= ?
            )
            SELECT *
            FROM ranked
            WHERE rn = 1
        """, (delivery_id, as_of))

    def get_secondary_reports(
        self,
        delivery_id: str,
        as_of: str,
    ) -> list[dict]:

        return self.db.query("""
            WITH ranked AS (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY delivery_id, metric
                        ORDER BY reported_on DESC
                    ) AS rn
                FROM secondary_reports.secondary_reports
                WHERE delivery_id = ?
                  AND reported_on <= ?
            )
            SELECT *
            FROM ranked
            WHERE rn = 1
        """, (delivery_id, as_of))

    def get_comparisons(
        self,
        case_id: str,
        as_of: str,
    ) -> list[dict]:

        return self.db.query("""
            SELECT t.*
            FROM ab_tests.ab_tests t
            JOIN delivery_report.delivery_report d
                ON t.delivery_id = d.delivery_id
            JOIN case_scopes.case_scopes s
                ON d.scope_id = s.scope_id
            WHERE s.case_id = ?
              AND t.reported_on <= ?
              AND d.delivery_date <= ?
            ORDER BY t.comparison_id, t.arm_id
        """, (case_id, as_of, as_of))

    def get_video_segments(
        self,
        delivery_id: str,
        as_of: str,
    ) -> list[dict]:

        return self.db.query("""
            SELECT *
            FROM video_segment_metrics.video_segment_metrics
            WHERE delivery_id = ?
              AND reported_on <= ?
            ORDER BY segment_start_ms
        """, (delivery_id, as_of))


repository = Repository()
