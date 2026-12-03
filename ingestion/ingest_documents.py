from pathlib import Path

from dotenv import load_dotenv

from database.save_metrics import save_metrics
from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown
from llm.openai_client import get_embeddings
from rag.kpi_extractor_rag import extract_financial_metrics
from vectorstore.postgres_vector_store import PostgresVectorStore, Retriever

load_dotenv()


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company/year from names such as 2024_Apple.pdf."""
    parts = pdf_file.stem.split("_")
    if parts and parts[0].isdigit():
        # Supports both YEAR_Company.pdf and YEAR_AnnualReport_Company.pdf.
        return parts[-1] if len(parts) > 1 else pdf_file.stem, parts[0]
    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1]), parts[-1]
    return pdf_file.stem, ""


def ingest_document(
    pdf_path: str,
    embeddings=None,
    vector_store: PostgresVectorStore | None = None,
) -> dict:
    """Convert, chunk, embed, store and extract KPIs for one PDF."""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists() or pdf_file.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    embeddings = embeddings or get_embeddings()
    vector_store = vector_store or PostgresVectorStore()

    company, year_text = parse_company_year(pdf_file)
    year = int(year_text) if year_text.isdigit() else None
    print(f"Ingesting {pdf_file.name}: company={company!r}, year={year!r}")

    markdown_file = PDFToMarkdownConverter().convert_pdf(
        pdf_path=str(pdf_file),
        output_dir="data/markdown",
    )
    chunks = chunk_markdown(markdown_file=markdown_file, embeddings=embeddings)
    stored_count = vector_store.upload_chunks(
        chunks=chunks,
        embeddings=embeddings,
        company=company,
        year=year,
        source_file=pdf_file.name,
    )

    metrics = None
    if year is not None:
        retriever = Retriever(vector_store, embeddings)
        metrics = extract_financial_metrics(
            retriever=retriever,
            company=company,
            year=year,
        )
        if metrics:
            save_metrics(company=company, year=year, metrics=metrics)

    return {
        "company": company,
        "year": year,
        "markdown_file": markdown_file,
        "chunks_created": len(chunks),
        "chunks_stored": stored_count,
        "metrics_extracted": metrics is not None,
    }


def ingest_directory(input_dir: str) -> list[dict]:
    """Ingest every PDF in a directory."""
    embeddings = get_embeddings()
    vector_store = PostgresVectorStore()
    vector_store.ensure_schema()
    pdf_files = sorted(Path(input_dir).glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF(s)")
    return [
        ingest_document(str(pdf_file), embeddings, vector_store)
        for pdf_file in pdf_files
    ]


if __name__ == "__main__":
    ingest_directory("data/raw_pdfs")
