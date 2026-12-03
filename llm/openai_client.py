
import os
import re
import time
import threading
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


# --------------------------------------------------
# GEMINI API KEY MANAGER
# --------------------------------------------------

class GeminiKeyManager:
    """Manages multiple Gemini API keys with rate-limit failover."""

    def __init__(self):
        self.lock = threading.RLock()
        self.clients = {}
        self.cooldowns = {}
        self.preferred_index = 0

    def get_keys(self):
        """Load configured Gemini keys, preserving their order."""

        keys = [
            os.getenv("GEMINI_API_KEY_1"),
            os.getenv("GEMINI_API_KEY_2"),
            os.getenv("GEMINI_API_KEY_3"),
        ]

        # Backward compatibility with the original single-key setup.
        if not any(keys):
            keys = [os.getenv("GEMINI_API_KEY")]

        return [
            key.strip()
            for key in keys
            if key and key.strip()
        ]

    def get_client(self, api_key):
        """Reuse an existing client for each API key."""

        if api_key not in self.clients:
            self.clients[api_key] = genai.Client(api_key=api_key)

        return self.clients[api_key]

    def call(self, request_function):
        """Try available keys and switch automatically on rate limits."""

        with self.lock:

            keys = self.get_keys()

            if not keys:
                raise RuntimeError(
                    "No Gemini API keys configured. "
                    "Check GEMINI_API_KEY_1, "
                    "GEMINI_API_KEY_2 and GEMINI_API_KEY_3."
                )

            # Start with the preferred key and then try the others.
            start = self.preferred_index % len(keys)

            ordered_indices = (
                list(range(start, len(keys)))
                + list(range(0, start))
            )

            available_indices = [
                index
                for index in ordered_indices
                if self.cooldowns.get(keys[index], 0) <= time.monotonic()
            ]

            # If every key is cooling down, wait for the earliest one.
            if not available_indices:

                earliest_key = min(
                    keys,
                    key=lambda key: self.cooldowns.get(key, 0)
                )

                wait_time = max(
                    0,
                    self.cooldowns.get(earliest_key, 0)
                    - time.monotonic()
                )

                wait_time = min(wait_time, 60)

                print(
                    f"All Gemini keys are temporarily cooling down. "
                    f"Waiting {wait_time:.1f} seconds."
                )

                time.sleep(wait_time)

                available_indices = ordered_indices

            errors = []

            for index in available_indices:

                api_key = keys[index]
                client = self.get_client(api_key)

                try:
                    result = request_function(client)

                    # Keep the successful key as the preferred key.
                    self.preferred_index = index

                    return result

                except Exception as exc:

                    if is_rate_limit_error(exc):

                        delay = get_retry_delay(exc, index)

                        self.cooldowns[api_key] = (
                            time.monotonic() + delay
                        )

                        print(
                            f"Gemini API key {index + 1} "
                            f"reached its rate limit. "
                            f"Switching to another key. "
                            f"Cooldown: {delay:.1f} seconds."
                        )

                        errors.append(
                            f"Key {index + 1}: rate limited"
                        )

                        continue

                    # Do not hide authentication, configuration,
                    # model or other unexpected errors.
                    raise

            raise RuntimeError(
                "All configured Gemini API keys are currently "
                "rate-limited. Please retry after the cooldown. "
                + "; ".join(errors)
            )


_KEY_MANAGER = GeminiKeyManager()


def get_gemini_client():
    """Return the currently preferred Gemini client."""

    keys = _KEY_MANAGER.get_keys()

    if not keys:
        raise RuntimeError("No Gemini API keys configured.")

    index = _KEY_MANAGER.preferred_index % len(keys)

    return _KEY_MANAGER.get_client(keys[index])


# Compatibility with existing project imports.
get_openai_client = get_gemini_client


# --------------------------------------------------
# RATE LIMIT DETECTION AND RETRY TIMING
# --------------------------------------------------

def is_rate_limit_error(exc: Exception) -> bool:

    message = str(exc).upper()

    return (
        "429" in message
        or "RESOURCE_EXHAUSTED" in message
        or "RATE LIMIT" in message
        or "TOO MANY REQUESTS" in message
    )


def get_retry_delay(exc: Exception, attempt: int = 0) -> float:
    """Extract Gemini's suggested retry delay when available."""

    message = str(exc)

    patterns = [
        r"retryDelay['\"]?\s*:\s*['\"]([\d.]+)s",
        r"retry in ([\d.]+)s",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            message,
            re.IGNORECASE
        )

        if match:
            return float(match.group(1)) + 3

    configured_delay = float(
        os.getenv("GEMINI_RETRY_DELAY", "30")
    )

    return min(
        configured_delay * (2 ** min(attempt, 3)),
        300
    )


# --------------------------------------------------
# EMBEDDING REQUEST MANAGEMENT
# --------------------------------------------------

_EMBEDDING_LOCK = threading.Lock()
_LAST_EMBED_REQUEST = 0.0

MIN_REQUEST_INTERVAL = 3.0
BATCH_SIZE = 100


def call_embedding_api(function):
    """Serialize embedding calls and use automatic key failover."""

    global _LAST_EMBED_REQUEST

    with _EMBEDDING_LOCK:

        elapsed = time.monotonic() - _LAST_EMBED_REQUEST

        remaining = MIN_REQUEST_INTERVAL - elapsed

        if remaining > 0:
            time.sleep(remaining)

        try:
            response = _KEY_MANAGER.call(function)

            _LAST_EMBED_REQUEST = time.monotonic()

            return response

        except Exception:
            _LAST_EMBED_REQUEST = time.monotonic()
            raise


# --------------------------------------------------
# GEMINI EMBEDDINGS
# --------------------------------------------------

class GeminiEmbeddings(Embeddings):
    """Gemini embeddings compatible with LangChain."""

    def __init__(self):

        self.model = os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "gemini-embedding-001"
        )

        self.dimensions = int(
            os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "1536")
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate document embeddings in batches."""

        if not texts:
            return []

        all_vectors = []

        total_batches = (
            len(texts) + BATCH_SIZE - 1
        ) // BATCH_SIZE

        print(
            f"Generating Gemini embeddings for {len(texts)} chunks "
            f"in {total_batches} batches."
        )

        for start in range(0, len(texts), BATCH_SIZE):

            batch = texts[start:start + BATCH_SIZE]

            batch_number = start // BATCH_SIZE + 1

            def generate_batch(client):

                return client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.dimensions,
                        task_type="RETRIEVAL_DOCUMENT",
                    ),
                )

            response = call_embedding_api(generate_batch)

            if not response.embeddings:
                raise RuntimeError(
                    "Gemini returned no document embeddings."
                )

            vectors = [
                embedding.values
                for embedding in response.embeddings
            ]

            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings, "
                    f"received {len(vectors)}."
                )

            all_vectors.extend(vectors)

            print(
                f"Embedding batch {batch_number}/"
                f"{total_batches} completed."
            )

        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Generate a query embedding."""

        def generate_query(client):

            return client.models.embed_content(
                model=self.model,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.dimensions,
                    task_type="RETRIEVAL_QUERY",
                ),
            )

        response = call_embedding_api(generate_query)

        if not response.embeddings:
            raise RuntimeError(
                "Gemini returned no query embedding."
            )

        return response.embeddings[0].values


def get_embeddings() -> GeminiEmbeddings:
    return GeminiEmbeddings()


# --------------------------------------------------
# STRUCTURED FINANCIAL ANALYSIS
# --------------------------------------------------

def get_structured_completion(
    prompt: str,
    response_model: type[BaseModel],
    model: str | None = None,
) -> BaseModel:
    """Generate structured financial analysis using Gemini."""

    model_name = model or os.getenv(
        "GEMINI_CHAT_MODEL",
        "gemini-3.5-flash-lite"
    )

    def generate_completion(client):

        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are an expert financial analyst. "
                    "Use only the supplied source context. "
                    "Never invent financial figures."
                ),
                response_mime_type="application/json",
                response_schema=response_model,
                temperature=0.1,
            ),
        )

    response = _KEY_MANAGER.call(generate_completion)

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty structured response."
        )

    return response_model.model_validate_json(response.text)
