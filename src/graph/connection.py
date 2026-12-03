"""One reusable Neo4j driver per process; credentials never enter results."""

import atexit
import os
from functools import lru_cache

from dotenv import load_dotenv
from neo4j import GraphDatabase


@lru_cache(maxsize=1)
def get_driver():
    load_dotenv()
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise ValueError("Set NEO4J_PASSWORD in the environment or .env")
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), password),
        connection_timeout=5,
        max_transaction_retry_time=5,
    )
    atexit.register(driver.close)
    return driver


def database() -> str:
    return os.getenv("NEO4J_DATABASE", "neo4j")
