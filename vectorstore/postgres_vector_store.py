
from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Iterable

from sqlalchemy import text

from database.postgres_sql import get_engine
from ingestion.embedding_pipeline import SequentialEmbeddingPipeline


class PostgresVectorStore:

    def __init__(self, engine=None):

        self.engine = engine or get_engine()
        self.embedding_pipeline = None

    # --------------------------------------------------
    # 1. CREATE / VERIFY DATABASE SCHEMA
    # --------------------------------------------------

    def ensure_schema(self, dimensions: int = 1536) -> None:

        if dimensions <= 0:
            raise ValueError(
                "Embedding dimensions must be positive."
            )

        with self.engine.begin() as connection:

            connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS vector")
            )

            connection.execute(
                text(f"""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        id BIGSERIAL PRIMARY KEY,
                        chunk_id VARCHAR(64) NOT NULL UNIQUE,
                        company VARCHAR(150) NOT NULL,
                        year INTEGER,
                        source_file VARCHAR(500) NOT NULL,
                        content TEXT NOT NULL,
                        embedding vector({int(dimensions)}) NOT NULL,
                        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                """)
            )

            connection.execute(
                text("""
                    CREATE INDEX IF NOT EXISTS ix_document_chunks_company_year
                    ON document_chunks (company, year)
                """)
            )

            connection.execute(
                text("""
                    CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding
                    ON document_chunks USING hnsw (embedding vector_cosine_ops)
                """)
            )

        print(
            f"PostgreSQL vector schema verified "
            f"({dimensions} dimensions)."
        )

    # --------------------------------------------------
    # 2. CONVERT PYTHON VECTOR TO PGVECTOR FORMAT
    # --------------------------------------------------

    @staticmethod
    def _vector_literal(values: Iterable[float]) -> str:

        return "[" + ",".join(
            f"{float(value):.10f}"
            for value in values
        ) + "]"

    # --------------------------------------------------
    # 3. UPLOAD DOCUMENT CHUNKS
    # --------------------------------------------------

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company,
        year,
        source_file,
    ):

        if not chunks:
            print("No chunks available for upload.")
            return 0

        # Initialize the pipeline once and reuse it.
        if self.embedding_pipeline is None:

            self.embedding_pipeline = SequentialEmbeddingPipeline(
                embeddings=embeddings
            )

        contents = [
            chunk.page_content
            for chunk in chunks
        ]

        print(
            f"\nPreparing {len(contents)} chunks "
            f"for {company} {year or ''}."
        )

        # Generate or reuse cached embeddings.
        # Work is processed through three sequential stages.
        vectors = self.embedding_pipeline.generate(chunks)

        if len(vectors) != len(contents):

            raise RuntimeError(
                "Embedding count does not match document chunk count."
            )

        # Normalize year.
        normalized_year = (
            int(year)
            if year not in (None, "")
            else None
        )

        # Validate all vectors before database modification.
        for index, vector in enumerate(vectors):

            if len(vector) != 1536:

                raise ValueError(
                    f"Chunk {index} has {len(vector)} dimensions. "
                    "Expected 1536."
                )

        print(
            "All embeddings validated. "
            "Writing chunks to Supabase..."
        )

        # Delete and insert within one transaction.
        # If insertion fails, the transaction rolls back.
        with self.engine.begin() as connection:

            connection.execute(
                text("""
                    DELETE FROM document_chunks
                    WHERE company = :company
                    AND year IS NOT DISTINCT FROM :year
                    AND source_file = :source_file
                """),
                {
                    "company": company,
                    "year": normalized_year,
                    "source_file": source_file,
                },
            )

            for content, vector in zip(contents, vectors):

                connection.execute(
                    text("""
                        INSERT INTO document_chunks (
                            chunk_id,
                            company,
                            year,
                            source_file,
                            content,
                            embedding
                        )
                        VALUES (
                            :chunk_id,
                            :company,
                            :year,
                            :source_file,
                            :content,
                            CAST(:embedding AS vector)
                        )
                    """),
                    {
                        "chunk_id": str(uuid.uuid4()),
                        "company": company,
                        "year": normalized_year,
                        "source_file": source_file,
                        "content": content,
                        "embedding": self._vector_literal(vector),
                    },
                )

        print(
            f"Successfully stored {len(contents)} chunks "
            f"for {company} {year or ''}."
        )

        return len(contents)

    # --------------------------------------------------
    # 4. SEARCH SIMILAR DOCUMENT CHUNKS
    # --------------------------------------------------

    def search(
        self,
        query,
        embeddings,
        company=None,
        year=None,
        top_k=5,
    ):

        query_vector = self._vector_literal(
            embeddings.embed_query(query)
        )

        with self.engine.begin() as connection:

            rows = connection.execute(
                text("""
                    SELECT
                        content,
                        company,
                        year,
                        source_file,
                        1 - (
                            embedding <=> CAST(:embedding AS vector)
                        ) AS similarity

                    FROM document_chunks

                    WHERE (
                        :company IS NULL
                        OR LOWER(company) = LOWER(:company)
                    )

                    AND (
                        :year IS NULL
                        OR year = :year
                    )

                    ORDER BY embedding <=> CAST(:embedding AS vector)

                    LIMIT :top_k
                """),
                {
                    "embedding": query_vector,
                    "company": company,
                    "year": year,
                    "top_k": top_k,
                },
            ).fetchall()

        return [
            SimpleNamespace(
                page_content=row.content,
                metadata={
                    "company": row.company,
                    "year": row.year,
                    "source_file": row.source_file,
                    "similarity": float(row.similarity),
                },
            )
            for row in rows
        ]


# --------------------------------------------------
# 5. RETRIEVER CLASS
# --------------------------------------------------

class Retriever:

    def __init__(self, vector_store, embeddings):

        self.vector_store = vector_store
        self.embeddings = embeddings

    def invoke(
        self,
        query,
        company=None,
        year=None,
        top_k=5,
    ):

        return self.vector_store.search(
            query=query,
            embeddings=self.embeddings,
            company=company,
            year=year,
            top_k=top_k,
        )
