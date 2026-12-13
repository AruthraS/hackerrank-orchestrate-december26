
import hashlib
import json
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError


class ResponseCache:

    CACHE_VERSION = "1"

    def __init__(self, db_path: Path):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    @contextmanager
    def connect(self):

        connection = sqlite3.connect(
            self.db_path,
            timeout=30,
        )

        try:

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()

            raise

        finally:

            connection.close()

    def initialize(self):

        with self.connect() as connection:

            connection.execute(
                "PRAGMA journal_mode=WAL"
            )

            connection.execute("""
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_cache_namespace
                ON response_cache(namespace)
            """)

    @staticmethod
    def hash_file(path: Path) -> str:

        digest = hashlib.sha256()

        with Path(path).open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):

                digest.update(chunk)

        return digest.hexdigest()

    @classmethod
    def build_key(
        cls,
        *,
        namespace: str,
        provider: str,
        model: str,
        prompt: str,
        response_schema: type[BaseModel],
        temperature: float = 0.0,
        system_instruction: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:

        payload = {
            "cache_version": cls.CACHE_VERSION,
            "namespace": namespace,
            "provider": provider,
            "model": model.removeprefix("models/"),
            "prompt": prompt,
            "schema": response_schema.model_json_schema(),
            "temperature": temperature,
            "system_instruction": system_instruction,
            "extra": extra or {},
        }

        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get(
        self,
        cache_key: str,
        response_schema: type[BaseModel],
    ):

        with self.connect() as connection:

            row = connection.execute(
                """
                SELECT response_json
                FROM response_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()

        if row is None:

            return None

        try:

            return response_schema.model_validate_json(
                row[0]
            )

        except ValidationError:

            # Invalid cached data must not be reused.
            self.delete(cache_key)

            return None

    def set(
        self,
        *,
        cache_key: str,
        namespace: str,
        response: BaseModel,
    ):

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        with self.connect() as connection:

            connection.execute(
                """
                INSERT INTO response_cache (
                    cache_key,
                    namespace,
                    response_json,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key)
                DO UPDATE SET
                    namespace = excluded.namespace,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    namespace,
                    response.model_dump_json(),
                    created_at,
                ),
            )

    def delete(self, cache_key: str):

        with self.connect() as connection:

            connection.execute(
                """
                DELETE FROM response_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            )

    def clear(
        self,
        namespace: str | None = None,
    ) -> int:

        with self.connect() as connection:

            if namespace is None:

                cursor = connection.execute(
                    "DELETE FROM response_cache"
                )

            else:

                cursor = connection.execute(
                    """
                    DELETE FROM response_cache
                    WHERE namespace = ?
                    """,
                    (namespace,),
                )

            return cursor.rowcount

    def count(
        self,
        namespace: str | None = None,
    ) -> int:

        with self.connect() as connection:

            if namespace is None:

                row = connection.execute(
                    "SELECT COUNT(*) FROM response_cache"
                ).fetchone()

            else:

                row = connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM response_cache
                    WHERE namespace = ?
                    """,
                    (namespace,),
                ).fetchone()

            return row[0]
