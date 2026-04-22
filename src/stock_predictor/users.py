from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import bcrypt

from stock_predictor.config import paths


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def users_db_path() -> Path:
    p = paths()
    return p.root / "data" / "users.json"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_users() -> Dict[str, Any]:
    path = users_db_path()
    if not path.exists():
        return {"version": 1, "users": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        # corrupted file; keep it simple for a student project
        return {"version": 1, "users": {}}
    if not isinstance(data, dict) or "users" not in data or not isinstance(data["users"], dict):
        return {"version": 1, "users": {}}
    data.setdefault("version", 1)
    return data


def _save_users(data: Dict[str, Any]) -> None:
    path = users_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def _verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def validate_registration(username: str, email: str, password: str, password2: str) -> Optional[str]:
    username = username.strip()
    email = email.strip().lower()

    if len(username) < 3 or len(username) > 30:
        return "Username must be 3–30 characters."
    if not re.fullmatch(r"[A-Za-z0-9_]+", username):
        return "Username can contain only letters, numbers, and underscore."
    if not EMAIL_RE.match(email):
        return "Enter a valid email address."
    if len(password) < 8:
        return "Password must be at least 8 characters."
    if password != password2:
        return "Passwords do not match."
    # simple strength checks
    if not re.search(r"[A-Z]", password):
        return "Password must contain at least 1 uppercase letter."
    if not re.search(r"[a-z]", password):
        return "Password must contain at least 1 lowercase letter."
    if not re.search(r"[0-9]", password):
        return "Password must contain at least 1 number."
    return None


def register_user(username: str, email: str, password: str) -> Tuple[bool, str]:
    username = username.strip()
    email = email.strip().lower()

    data = _load_users()
    users = data["users"]

    if username in users:
        return False, "Username already exists."
    for u in users.values():
        if isinstance(u, dict) and u.get("email", "").lower() == email:
            return False, "Email already registered."

    users[username] = {
        "username": username,
        "email": email,
        "password_hash": _hash_password(password),
        "created_at_utc": _utc_now_iso(),
        "last_login_utc": None,
    }
    _save_users(data)
    return True, "Registered successfully."


def authenticate(username: str, password: str) -> Tuple[bool, str]:
    username = username.strip()
    data = _load_users()
    user = data["users"].get(username)
    if not isinstance(user, dict):
        return False, "Invalid username or password."
    if not _verify_password(password, user.get("password_hash", "")):
        return False, "Invalid username or password."

    user["last_login_utc"] = _utc_now_iso()
    _save_users(data)
    return True, "Login successful."


def get_user(username: str) -> Optional[Dict[str, Any]]:
    data = _load_users()
    user = data["users"].get(username)
    if not isinstance(user, dict):
        return None
    safe = dict(user)
    safe.pop("password_hash", None)
    return safe

