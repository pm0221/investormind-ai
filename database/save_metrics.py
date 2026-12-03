
from sqlalchemy import text

from database.postgres_sql import get_engine


def _as_text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item) for item in value)
    return str(value)


def save_metrics(company: str, year: int, metrics: dict) -> None:
    """Persist extracted financial KPIs to the existing PostgreSQL table."""
    query = """
    INSERT INTO financial_metrics (
        company, year, revenue, net_income, operating_income, cash_flow,
        total_assets, total_liabilities, risk_factors, growth_drivers
    )
    VALUES (
        :company, :year, :revenue, :net_income, :operating_income, :cash_flow,
        :total_assets, :total_liabilities, :risk_factors, :growth_drivers
    )
    """
    params = {
        "company": company,
        "year": str(year),
        "revenue": _as_text(metrics.get("Revenue", metrics.get("revenue"))),
        "net_income": _as_text(metrics.get("Net Income", metrics.get("net_income"))),
        "operating_income": _as_text(metrics.get("Operating Income", metrics.get("operating_income"))),
        "cash_flow": _as_text(metrics.get("Cash Flow from Operating Activities", metrics.get("cash_flow"))),
        "total_assets": _as_text(metrics.get("Total Assets", metrics.get("total_assets"))),
        "total_liabilities": _as_text(metrics.get("Total Liabilities", metrics.get("total_liabilities"))),
        "risk_factors": _as_text(metrics.get("Top Risk Factors", metrics.get("risk_factors"))),
        "growth_drivers": _as_text(metrics.get("Top Growth Drivers", metrics.get("growth_drivers"))),
    }

    with get_engine().begin() as connection:
        connection.execute(text(query), params)

    print(f"Successfully saved metrics for {company} {year}")
