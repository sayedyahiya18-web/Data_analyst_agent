"""Authentication (JWT), RBAC, secret encryption and audit logging."""
import base64
import hashlib
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from cryptography.fernet import Fernet
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from .models import AuditLog, Dataset, User

settings = get_settings()
oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

ROLE_RANK = {"viewer": 0, "analyst": 1, "admin": 2}


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode()[:72], bcrypt.gensalt()).decode()


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode()[:72], hashed.encode())
    except ValueError:
        return False


def create_token(user: User) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_minutes)
    return jwt.encode({"sub": str(user.id), "role": user.role, "exp": exp}, settings.secret_key, algorithm="HS256")


def _fernet() -> Fernet:
    key = settings.encryption_key
    if not key:
        key = base64.urlsafe_b64encode(hashlib.sha256(settings.secret_key.encode()).digest()).decode()
    return Fernet(key.encode())


def encrypt(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def decrypt(value: str) -> str:
    return _fernet().decrypt(value.encode()).decode()


def mask(value: str | None) -> str | None:
    if not value:
        return None
    return value[:4] + "•" * 8 + value[-4:] if len(value) > 12 else "•" * 8


def get_current_user(token: str = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")
    user = db.get(User, int(payload["sub"]))
    if not user or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found or inactive")
    return user


def require_role(min_role: str):
    def dep(user: User = Depends(get_current_user)) -> User:
        if ROLE_RANK.get(user.role, -1) < ROLE_RANK[min_role]:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Requires role '{min_role}' or higher")
        return user
    return dep


def can_read_dataset(user: User, ds: Dataset) -> bool:
    return user.role == "admin" or ds.owner_id == user.id or user.id in (ds.shared_with or [])


def can_write_dataset(user: User, ds: Dataset) -> bool:
    return user.role == "admin" or (ds.owner_id == user.id and user.role != "viewer")


def audit(db: Session, user: User | None, action: str, obj: str = "", **detail):
    """Record an audit event. `obj` identifies the affected object (dataset id, email...)."""
    db.add(AuditLog(user_id=user.id if user else None, action=action, target=obj, detail=detail))
    db.commit()
