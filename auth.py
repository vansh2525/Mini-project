from typing import Dict, Tuple

from utils import USERS_FILE, ensure_data_files, hash_password, load_json, save_json


def register_user(name: str, email: str, password: str) -> Tuple[bool, str]:
    """Register a new user account."""
    ensure_data_files()
    users = load_json(USERS_FILE)

    email_key = email.strip().lower()
    if not email_key or not name.strip() or not password:
        return False, "All fields are required."

    if email_key in users:
        return False, "This email is already registered."

    users[email_key] = {
        "name": name.strip(),
        "email": email_key,
        "password_hash": hash_password(password),
    }
    save_json(USERS_FILE, users)
    return True, "Registration successful. Please log in."


def login_user(email: str, password: str) -> Tuple[bool, str, Dict]:
    """Validate login credentials."""
    ensure_data_files()
    users = load_json(USERS_FILE)
    email_key = email.strip().lower()

    user = users.get(email_key)
    if user is None:
        return False, "No account found for this email.", {}

    if user.get("password_hash") != hash_password(password):
        return False, "Incorrect password.", {}

    return True, f"Welcome back, {user.get('name', 'User')}!", user
