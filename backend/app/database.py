from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from pymongo import DESCENDING, MongoClient
from pymongo.database import Database

from app.config import MONGO_DB_NAME, MONGO_URI


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    return MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)


def get_db() -> Database:
    return get_mongo_client()[MONGO_DB_NAME]


def check_db_connection() -> bool:
    try:
        get_mongo_client().admin.command("ping")
        return True
    except Exception:
        return False


def _serialize_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "_id" in out:
        out["id"] = str(out.pop("_id"))
    return out


def insert_assessment(record: dict[str, Any]) -> str:
    payload = {
        **record,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    res = get_db()["assessments"].insert_one(payload)
    return str(res.inserted_id)


def list_assessments(limit: int = 20) -> list[dict[str, Any]]:
    cursor = get_db()["assessments"].find().sort("created_at", DESCENDING).limit(limit)
    return [_serialize_doc(doc) for doc in cursor]


def count_assessments() -> int:
    return int(get_db()["assessments"].count_documents({}))


def log_interaction(
    endpoint: str,
    request_payload: dict[str, Any],
    response_payload: dict[str, Any],
) -> str | None:
    """Best-effort logging of user requests, predictions, and agent responses."""
    try:
        payload = {
            "endpoint": endpoint,
            "request": request_payload,
            "response": response_payload,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        res = get_db()["interactions"].insert_one(payload)
        return str(res.inserted_id)
    except Exception:
        return None