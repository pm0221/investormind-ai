import os
import re
from urllib.parse import quote

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not configured.")
    return value


def get_engine(database: str | None = None):
    """Create a SQLAlchemy PostgreSQL engine from DATABASE_URL or PG variables."""
    database = database or os.getenv("POSTGRES_DATABASE", "investor_intelligence")
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return create_engine(database_url, pool_pre_ping=True)

    host = _required_env("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = _required_env("POSTGRES_USER")
    password = _required_env("POSTGRES_PASSWORD")
    sslmode = os.getenv("POSTGRES_SSLMODE", "prefer")

    connection_string = (
        f"postgresql+psycopg2://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/{database}?sslmode={quote(sslmode, safe='')}"
    )
    return create_engine(connection_string, pool_pre_ping=True)


def create_database() -> None:
    """Create the configured database if it does not already exist."""
    target_db = _required_env("POSTGRES_DATABASE")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", target_db):
        raise ValueError("POSTGRES_DATABASE must be a simple SQL identifier.")

    host = _required_env("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = _required_env("POSTGRES_USER")
    password = _required_env("POSTGRES_PASSWORD")
    sslmode = os.getenv("POSTGRES_SSLMODE", "prefer")

    connection = psycopg2.connect(
        host=host,
        port=port,
        database="postgres",
        user=user,
        password=password,
        sslmode=sslmode,
    )
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
            if cursor.fetchone() is None:
                cursor.execute(f'CREATE DATABASE "{target_db}"')
                print(f"Created PostgreSQL database: {target_db}")
            else:
                print(f"PostgreSQL database already exists: {target_db}")
    finally:
        connection.close()
