"""Passwords, bearer sessions, and server-side membership checks."""

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import BoundedSemaphore
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from revpilot.db.session import get_session
from revpilot.workspaces.models import LoginSession, Membership, User, Workspace

bearer = HTTPBearer(auto_error=False)
Db = Annotated[Session, Depends(get_session)]
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
SESSION_TTL = timedelta(hours=12)
_scrypt_slots = BoundedSemaphore(2)


def _derive(password: str, salt: bytes) -> str:
    with _scrypt_slots:
        return hashlib.scrypt(
            password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2
        ).hex()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${salt.hex()}${_derive(password, salt)}"


def check_password(password: str, encoded: str | None) -> bool:
    # Do the same amount of expensive work when the account does not exist.
    if encoded is None:
        _derive(password, bytes(16))
        return False
    _, salt, digest = encoded.split("$")
    return hmac.compare_digest(_derive(password, bytes.fromhex(salt)), digest)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_session(db: Session, user_id: str) -> str:
    now = datetime.now(UTC)
    db.execute(
        delete(LoginSession).where(LoginSession.user_id == user_id, LoginSession.expires_at <= now)
    )
    token = secrets.token_urlsafe(32)
    db.add(
        LoginSession(token_hash=token_hash(token), user_id=user_id, expires_at=now + SESSION_TTL)
    )
    return token


def signed_in(db: Db, credentials: Credentials) -> User:
    if credentials and len(credentials.credentials) == 43:
        user = db.scalar(
            select(User)
            .join(LoginSession, LoginSession.user_id == User.id)
            .where(
                LoginSession.token_hash == token_hash(credentials.credentials),
                LoginSession.expires_at > datetime.now(UTC),
            )
        )
        if user is not None:
            return user
    raise HTTPException(401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})


CurrentUser = Annotated[User, Depends(signed_in)]


@dataclass(frozen=True)
class Access:
    workspace: Workspace
    user: User
    role: str


def workspace_access(workspace_id: str, db: Db, user: CurrentUser) -> Access:
    result = db.execute(
        select(Workspace, Membership.role)
        .join(Membership, Membership.workspace_id == Workspace.id)
        .where(Workspace.id == workspace_id, Membership.user_id == user.id)
    ).one_or_none()
    if result is None:
        raise HTTPException(404, "Workspace not found.")
    return Access(result[0], user, result[1])


def manage_workspace(access: Annotated[Access, Depends(workspace_access)]) -> Access:
    if access.role not in {"owner", "admin"}:
        raise HTTPException(403, "An owner or admin is required.")
    return access


def own_workspace(access: Annotated[Access, Depends(workspace_access)]) -> Access:
    if access.role != "owner":
        raise HTTPException(403, "A workspace owner is required.")
    return access


Tenant = Annotated[Access, Depends(workspace_access)]
Manager = Annotated[Access, Depends(manage_workspace)]
Owner = Annotated[Access, Depends(own_workspace)]
