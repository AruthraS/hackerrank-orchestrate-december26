import hashlib

import pytest

from pydantic import BaseModel

from data.cache import ResponseCache


class SampleResponse(BaseModel):

    objective: str
    outcomes: int


class UpdatedResponse(BaseModel):

    objective: str
    outcomes: int
    confidence: float


@pytest.fixture
def cache(tmp_path):

    return ResponseCache(
        tmp_path / "cache.sqlite"
    )


def build_key(cache, **kwargs):

    params = {
        "namespace": "planner",
        "provider": "google",
        "model": "test-model",
        "prompt": "Analyze campaign.",
        "response_schema": SampleResponse,
    }

    params.update(kwargs)

    return cache.build_key(**params)


def save_response(cache, key):

    cache.set(
        cache_key=key,
        namespace="planner",
        response=SampleResponse(
            objective="cost_per_outcome",
            outcomes=15,
        ),
    )


def test_cache_initialization(cache):

    assert cache.db_path.exists()

    assert cache.count() == 0


def test_deterministic_key(cache):

    assert build_key(cache) == build_key(cache)


def test_prompt_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        prompt="Different campaign.",
    )


def test_model_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        model="another-model",
    )


def test_schema_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        response_schema=UpdatedResponse,
    )


def test_temperature_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        temperature=0.5,
    )


def test_system_instruction_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        system_instruction="Do not invent evidence.",
    )


def test_namespace_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        namespace="evaluator",
    )


def test_provider_changes_key(cache):

    assert build_key(cache) != build_key(
        cache,
        provider="other-provider",
    )


def test_model_normalization(cache):

    assert build_key(cache) == build_key(
        cache,
        model="models/test-model",
    )


def test_cache_miss(cache):

    assert cache.get(
        "missing-key",
        SampleResponse,
    ) is None


def test_cache_set_and_get(cache):

    key = build_key(cache)

    save_response(cache, key)

    result = cache.get(
        key,
        SampleResponse,
    )

    assert isinstance(result, SampleResponse)

    assert result.outcomes == 15


def test_cache_persistence(cache):

    key = build_key(cache)

    save_response(cache, key)

    reopened = ResponseCache(cache.db_path)

    assert reopened.get(
        key,
        SampleResponse,
    ).outcomes == 15


def test_invalid_cached_response(cache):

    key = build_key(cache)

    save_response(cache, key)

    with cache.connect() as connection:

        connection.execute(
            """
            UPDATE response_cache
            SET response_json = ?
            WHERE cache_key = ?
            """,
            ("invalid-json", key),
        )

    assert cache.get(
        key,
        SampleResponse,
    ) is None

    assert cache.count() == 0


def test_delete(cache):

    key = build_key(cache)

    save_response(cache, key)

    cache.delete(key)

    assert cache.count() == 0


def test_clear_namespace(cache):

    save_response(cache, build_key(cache))

    cache.set(
        cache_key="other-key",
        namespace="creative_analysis",
        response=SampleResponse(
            objective="test",
            outcomes=10,
        ),
    )

    assert cache.clear("planner") == 1

    assert cache.count() == 1

    assert cache.count("creative_analysis") == 1


def test_clear_all(cache):

    save_response(cache, build_key(cache))

    assert cache.clear() == 1

    assert cache.count() == 0


def test_file_hash(tmp_path):

    path = tmp_path / "creative.jpg"

    path.write_bytes(b"sample-media")

    expected = hashlib.sha256(
        b"sample-media"
    ).hexdigest()

    assert ResponseCache.hash_file(path) == expected


def test_media_hash_changes_key(cache):

    assert build_key(
        cache,
        extra={"media_hash": "hash-a"},
    ) != build_key(
        cache,
        extra={"media_hash": "hash-b"},
    )


def test_extra_order_independent(cache):

    assert build_key(
        cache,
        extra={"a": 1, "b": 2},
    ) == build_key(
        cache,
        extra={"b": 2, "a": 1},
    )
