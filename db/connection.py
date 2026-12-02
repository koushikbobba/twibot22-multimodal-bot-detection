"""Engine + session management for the bot-detection database."""

import os
from contextlib import contextmanager
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and fill in your Supabase credentials."
        )
    return value


def get_database_url() -> str:
    user = _require("POSTGRES_USER")
    password = _require("POSTGRES_PASSWORD")
    host = _require("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT", "5432")
    database = os.getenv("POSTGRES_DB", "postgres")
    # Supabase passwords routinely contain characters that are not URL-safe.
    return (
        f"postgresql+psycopg2://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{database}"
    )


# The session pooler limits connections, so each process keeps a small fixed pool.
# pool_pre_ping avoids handing out connections the pooler has already dropped
# after an idle period.
engine = create_engine(
    get_database_url(),
    pool_size=2,
    max_overflow=0,
    pool_pre_ping=True,
    connect_args={"connect_timeout": 15},
    future=True,
)


@event.listens_for(engine, "connect")
def _read_floats_exactly(dbapi_connection, _record):
    # Supabase defaults to extra_float_digits=0, which rounds doubles to 15 digits on read.
    dbapi_connection.autocommit = True
    with dbapi_connection.cursor() as cursor:
        cursor.execute("SET extra_float_digits = 3")
    dbapi_connection.autocommit = False


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def get_session():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
