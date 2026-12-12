import sqlite3
from contextlib import contextmanager
from pathlib import Path

from config import settings


class Database:

    DATABASES = (
        "ab_tests",
        "ad_limits",
        "ads",
        "case_scopes",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "video_segment_metrics",
    )

    def __init__(self, dataset_dir: Path = settings.dataset_dir):
        self.dataset_dir = dataset_dir

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(":memory:", uri=True)
        conn.row_factory = sqlite3.Row

        try:
            for name in self.DATABASES:
                path = self.dataset_dir / f"{name}.sqlite"

                if not path.is_file():
                    raise FileNotFoundError(path)

                uri = f"{path.resolve().as_uri()}?mode=ro"

                conn.execute(
                    f'ATTACH DATABASE ? AS "{name}"',
                    (uri,),
                )

            conn.execute("PRAGMA query_only = ON")

            yield conn

        finally:
            conn.close()

    def query(
        self,
        sql: str,
        params: tuple = (),
    ) -> list[dict]:

        with self.connect() as conn:
            cursor = conn.execute(sql, params)

            return [dict(row) for row in cursor.fetchall()]


db = Database()
