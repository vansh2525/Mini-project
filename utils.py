import hashlib
import json
from pathlib import Path
from typing import Any, Dict


DATA_DIR = Path("data")
USERS_FILE = DATA_DIR / "users.json"


def ensure_data_files() -> None:
    """Ensure data directory and users file exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not USERS_FILE.exists():
        USERS_FILE.write_text("{}", encoding="utf-8")


def load_json(file_path: Path) -> Dict[str, Any]:
    """Load JSON safely and return dictionary."""
    if not file_path.exists():
        return {}
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_json(file_path: Path, payload: Dict[str, Any]) -> None:
    """Save dictionary to JSON file with indentation."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def hash_password(password: str) -> str:
    """Hash a password using SHA-256."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()
