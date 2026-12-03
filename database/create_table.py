from sqlalchemy import text

from database.postgres_sql import get_engine
from vectorstore.create_index import create_index


def create_tables() -> None:
    """Create relational KPI storage and the pgvector document-chunk schema."""
    engine = get_engine()
    query = """
    CREATE TABLE IF NOT EXISTS financial_metrics (
        id SERIAL PRIMARY KEY,
        company VARCHAR(100),
        year VARCHAR(10),
        revenue TEXT,
        net_income TEXT,
        operating_income TEXT,
        cash_flow TEXT,
        total_assets TEXT,
        total_liabilities TEXT,
        risk_factors TEXT,
        growth_drivers TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    with engine.begin() as connection:
        connection.execute(text(query))
    create_index()
    print("Financial metrics and document vector tables are ready.")
