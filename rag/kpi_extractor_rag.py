
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ConfigDict

from llm.openai_client import get_structured_completion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class FinancialMetrics(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    revenue: str | int | None = Field(None, alias="Revenue")
    net_income: str | int | None = Field(None, alias="Net Income")
    operating_income: str | int | None = Field(None, alias="Operating Income")
    cash_flow: str | int | None = Field(
        None, alias="Cash Flow from Operating Activities"
    )
    total_assets: str | int | None = Field(None, alias="Total Assets")
    total_liabilities: str | int | None = Field(None, alias="Total Liabilities")
    risk_factors: str | list | None = Field(None, alias="Top Risk Factors")
    growth_drivers: str | list | None = Field(None, alias="Top Growth Drivers")


def retrieve_context(retriever, company: str, year: int) -> str:
    """Retrieve report passages relevant to financial KPI extraction."""
    query = (
        f"Annual report financial statements, income statement, balance sheet, "
        f"cash flow statement, risks, growth drivers and financial performance "
        f"for {company} fiscal year {year}"
    )

    documents = retriever.invoke(
        query=query,
        company=company,
        year=year,
        top_k=20,
    )

    return "\n\n".join(document.page_content for document in documents)


def build_extraction_prompt(company: str, year: int, context: str) -> str:
    return f"""
Company: {company}
Fiscal year: {year}

Source context retrieved from the company's annual report:
{context}

Extract:
1. Revenue
2. Net Income
3. Operating Income
4. Cash Flow from Operating Activities
5. Total Assets
6. Total Liabilities
7. Top Risk Factors
8. Top Growth Drivers

Rules:
- Use only the supplied source context.
- Return null for information not present in the context.
- Preserve reported financial values and units exactly.
- Do not calculate or infer missing financial figures.
- Keep risks and growth drivers concise and grounded in the report.
"""


def extract_financial_metrics(retriever, company: str, year: int) -> dict:
    """Run retrieval-augmented structured KPI extraction."""
    context = retrieve_context(retriever, company, year)

    if not context.strip():
        raise RuntimeError(
            f"No report chunks found for {company} {year}. "
            "Ingest the annual report before extracting KPIs."
        )

    result = get_structured_completion(
        prompt=build_extraction_prompt(company, year, context),
        response_model=FinancialMetrics,
    )

    return result.model_dump(by_alias=False)


if __name__ == "__main__":
    from llm.openai_client import get_embeddings
    from vectorstore.postgres_vector_store import PostgresVectorStore, Retriever

    company, year = "Apple", 2024

    retriever = Retriever(PostgresVectorStore(), get_embeddings())

    metrics = extract_financial_metrics(retriever, company, year)
    print(metrics)

    from database.save_metrics import save_metrics

    save_metrics(company=company, year=year, metrics=metrics)
