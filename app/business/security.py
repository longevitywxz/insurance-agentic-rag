"""Migrated BCrypt hashes remain valid; old Java JWTs deliberately expire."""

import os, secrets
from datetime import datetime, timedelta, timezone
import bcrypt, jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from app.business.database import Session, users
from app.core.config import SERVICE_ROOT

bearer = HTTPBearer(auto_error=False)


def secret():
    value = os.getenv("APP_JWT_SECRET")
    if value:
        return value
    path = SERVICE_ROOT / "data/jwt-secret.local"
    if not path.exists():
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(secrets.token_urlsafe(48))
        except FileExistsError:
            pass
    return path.read_text(encoding="utf-8").strip()


def hash_password(value):
    if len(value.encode()) > 72:
        raise HTTPException(422, "Password exceeds BCrypt 72-byte limit")
    return bcrypt.hashpw(value.encode(), bcrypt.gensalt()).decode()


def verify_password(value, hashed):
    try:
        return len(value.encode()) <= 72 and bcrypt.checkpw(
            value.encode(), hashed.encode()
        )
    except (ValueError, TypeError):
        return False


def login_response(user):
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "sub": str(user["id"]),
            "iss": "project-one-python",
            "iat": now,
            "exp": now + timedelta(hours=12),
        },
        secret(),
        algorithm="HS256",
    )
    return {
        "token": token,
        "userId": user["id"],
        "username": user["username"],
        "role": user["role"],
    }


def current_user(auth: HTTPAuthorizationCredentials | None = Depends(bearer)):
    try:
        if auth is None:
            raise ValueError()
        claims = jwt.decode(
            auth.credentials,
            secret(),
            algorithms=["HS256"],
            issuer="project-one-python",
        )
        with Session() as db:
            user = (
                db.execute(select(users).where(users.c.id == int(claims["sub"])))
                .mappings()
                .first()
            )
        if not user or not user["enabled"]:
            raise ValueError()
        return dict(user)
    except (jwt.PyJWTError, ValueError, KeyError):
        raise HTTPException(401, "Login required") from None
