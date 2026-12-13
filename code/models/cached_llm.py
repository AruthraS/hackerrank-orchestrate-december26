
import asyncio

from contextlib import asynccontextmanager
from typing import TypeVar

from pydantic import BaseModel

from data.cache import ResponseCache
from models.llm import LLMClient


T = TypeVar("T", bound=BaseModel)


class CachedLLMClient:

    def __init__(
        self,
        llm: LLMClient,
        cache: ResponseCache,
        enabled: bool = True,
    ):

        self.llm = llm

        self.cache = cache

        self.enabled = enabled

        self._locks = {}

        self._locks_guard = asyncio.Lock()

    @asynccontextmanager
    async def key_lock(self, cache_key: str):

        async with self._locks_guard:

            if cache_key not in self._locks:

                self._locks[cache_key] = [
                    asyncio.Lock(),
                    0,
                ]

            entry = self._locks[cache_key]

            entry[1] += 1

            lock = entry[0]

        try:

            async with lock:

                yield

        finally:

            async with self._locks_guard:

                entry[1] -= 1

                if entry[1] == 0:

                    del self._locks[cache_key]

    async def generate_structured(
        self,
        *,
        case_id: str,
        task: str,
        prompt: str,
        response_schema: type[T],
        model: str | None = None,
        temperature: float = 0.0,
        system_instruction: str | None = None,
        use_cache: bool = True,
    ) -> T:

        selected_model = model or self.llm.model

        params = {
            "case_id": case_id,
            "task": task,
            "prompt": prompt,
            "response_schema": response_schema,
            "model": selected_model,
            "temperature": temperature,
            "system_instruction": system_instruction,
        }

        if not self.enabled or not use_cache:

            return await self.llm.generate_structured(
                **params
            )

        cache_key = self.cache.build_key(
            namespace=task,
            provider=self.llm.provider,
            model=selected_model,
            prompt=prompt,
            response_schema=response_schema,
            temperature=temperature,
            system_instruction=system_instruction,
        )

        async with self.key_lock(cache_key):

            cached = await asyncio.to_thread(
                self.cache.get,
                cache_key,
                response_schema,
            )

            if cached is not None:

                self.llm.usage_tracker.record_cache_hit(
                    case_id=case_id,
                    task=task,
                    provider=self.llm.provider,
                    model=selected_model,
                )

                return cached

            result = await self.llm.generate_structured(
                **params
            )

            await asyncio.to_thread(
                self.cache.set,
                cache_key=cache_key,
                namespace=task,
                response=result,
            )

            return result
