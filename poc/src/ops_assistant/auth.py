"""Password verification, JWT handling and the current-user dependency."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException, Request, status

from .config import settings
from .db import pool

_hasher = PasswordHasher()
# Verified against when the username doesn't exist, so timing doesn't reveal valid usernames.
_DUMMY_HASH = _hasher.hash("dummy-password")


@dataclass(frozen=True)
class User:
    username: str
    role: str
    customer_id: str | None


async def authenticate(username: str, password: str) -> User | None:
    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT username, password_hash, role, customer_id FROM users WHERE username = %s",
                (username,),
            )
        ).fetchone()
    try:
        _hasher.verify(row[1] if row else _DUMMY_HASH, password)
    except VerifyMismatchError:
        return None
    if not row:
        return None
    return User(username=row[0], role=row[2], customer_id=row[3])


def create_token(user: User) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": user.username,
        "role": user.role,
        "customer_id": user.customer_id,
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def current_user(request: Request) -> User:
    token = request.cookies.get(settings.cookie_name)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not logged in")
    try:
        data = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired session")
    return User(username=data["sub"], role=data["role"], customer_id=data.get("customer_id"))
