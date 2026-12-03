
import hashlib
import json
import os
from pathlib import Path

from llm.openai_client import get_embeddings


class SequentialEmbeddingPipeline:

    def __init__(
        self,
        cache_directory="data/embedding_cache",
        number_of_stages=3,
        embeddings=None,
    ):
        self.cache_directory = Path(cache_directory)
        self.cache_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        if number_of_stages < 1:
            raise ValueError("Number of stages must be at least 1.")

        self.number_of_stages = number_of_stages
        self.embeddings = embeddings or get_embeddings()

        self.model = os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "gemini-embedding-001",
        )

        self.dimensions = self.embeddings.dimensions
        self.task_type = "RETRIEVAL_DOCUMENT"

    def _get_hash(self, content):

        identity = (
            f"{self.model}|"
            f"{self.dimensions}|"
            f"{self.task_type}|"
            f"{content}"
        )

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    def _cache_path(self, chunk_hash):

        return self.cache_directory / f"{chunk_hash}.json"

    def _load_cached_embedding(self, chunk_hash):

        cache_path = self._cache_path(chunk_hash)

        if not cache_path.exists():
            return None

        try:
            data = json.loads(
                cache_path.read_text(encoding="utf-8")
            )

            vector = data.get("embedding")

            if (
                data.get("model") != self.model
                or data.get("dimensions") != self.dimensions
                or data.get("task_type") != self.task_type
                or not isinstance(vector, list)
                or len(vector) != self.dimensions
            ):
                return None

            return vector

        except (OSError, ValueError, TypeError):
            return None

    def _save_cached_embedding(self, chunk_hash, vector):

        cache_path = self._cache_path(chunk_hash)
        temporary_path = cache_path.with_suffix(".tmp")

        data = {
            "model": self.model,
            "dimensions": self.dimensions,
            "task_type": self.task_type,
            "embedding": vector,
        }

        temporary_path.write_text(
            json.dumps(data),
            encoding="utf-8",
        )

        temporary_path.replace(cache_path)

    def generate(self, chunks):

        if not chunks:
            return []

        contents = [
            chunk.page_content
            for chunk in chunks
        ]

        hashes = [
            self._get_hash(content)
            for content in contents
        ]

        results = [None] * len(contents)
        missing_indices = []

        # Load previously generated embeddings.
        for index, chunk_hash in enumerate(hashes):

            cached = self._load_cached_embedding(chunk_hash)

            if cached is not None:
                results[index] = cached
            else:
                missing_indices.append(index)

        reused = len(contents) - len(missing_indices)

        print(
            f"Embedding cache: {reused} reused, "
            f"{len(missing_indices)} remaining."
        )

        if not missing_indices:
            return results

        total_missing = len(missing_indices)

        # Divide missing chunks into three balanced stages.
        stages = [
            missing_indices[
                (total_missing * stage) // self.number_of_stages:
                (total_missing * (stage + 1)) // self.number_of_stages
            ]
            for stage in range(self.number_of_stages)
        ]

        for stage_number, stage_indices in enumerate(stages, start=1):

            if not stage_indices:
                continue

            print(
                f"\nStarting workload stage "
                f"{stage_number}/{self.number_of_stages}: "
                f"{len(stage_indices)} chunks."
            )

            stage_texts = [
                contents[index]
                for index in stage_indices
            ]

            stage_vectors = self.embeddings.embed_documents(
                stage_texts
            )

            if len(stage_vectors) != len(stage_indices):
                raise RuntimeError(
                    "Embedding count does not match stage chunk count."
                )

            for index, vector in zip(stage_indices, stage_vectors):

                if len(vector) != self.dimensions:
                    raise RuntimeError(
                        "Unexpected embedding dimensions."
                    )

                results[index] = vector

                # Save each successful vector immediately.
                self._save_cached_embedding(
                    hashes[index],
                    vector,
                )

            print(
                f"Completed workload stage "
                f"{stage_number}/{self.number_of_stages}."
            )

        if any(vector is None for vector in results):
            raise RuntimeError(
                "Some document chunks do not have embeddings."
            )

        print(
            f"\nEmbedding pipeline completed: "
            f"{len(results)} vectors generated or reused."
        )

        return results
