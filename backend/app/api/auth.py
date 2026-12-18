from fastapi import APIRouter, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from fastapi import Depends
from pydantic import BaseModel, EmailStr, Field

from ..models import User
from ..security import audit, create_token, hash_password, verify_password
from .deps import DB, Admin, CurrentUser, Session

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    full_name: str = ""


def _user_out(u: User) -> dict:
    return {"id": u.id, "email": u.email, "full_name": u.full_name, "role": u.role, "is_active": u.is_active,
            "created_at": u.created_at}


@router.post("/register")
def register(body: RegisterIn, db: Session = DB):
    if db.query(User).filter_by(email=body.email.lower()).first():
        raise HTTPException(400, "An account with this email already exists")
    first = db.query(User).count() == 0
    u = User(email=body.email.lower(), full_name=body.full_name, password_hash=hash_password(body.password),
             role="admin" if first else "analyst")
    db.add(u)
    db.commit()
    db.refresh(u)
    audit(db, u, "auth.register", u.email)
    return {"access_token": create_token(u), "token_type": "bearer", "user": _user_out(u)}


@router.post("/login")
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = DB):
    u = db.query(User).filter_by(email=form.username.lower()).first()
    if not u or not verify_password(form.password, u.password_hash):
        audit(db, None, "auth.login_failed", form.username)
        raise HTTPException(401, "Incorrect email or password")
    if not u.is_active:
        raise HTTPException(403, "Account disabled")
    audit(db, u, "auth.login", u.email)
    return {"access_token": create_token(u), "token_type": "bearer", "user": _user_out(u)}


@router.get("/me")
def me(user: User = CurrentUser):
    return _user_out(user)


@router.get("/users")
def users(db: Session = DB, _: User = Admin):
    return [_user_out(u) for u in db.query(User).order_by(User.id).all()]


class UserPatch(BaseModel):
    role: str | None = None
    is_active: bool | None = None


@router.patch("/users/{uid}")
def patch_user(uid: int, body: UserPatch, db: Session = DB, admin: User = Admin):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    if body.role:
        if body.role not in ("admin", "analyst", "viewer"):
            raise HTTPException(400, "Invalid role")
        u.role = body.role
    if body.is_active is not None:
        if u.id == admin.id and not body.is_active:
            raise HTTPException(400, "You cannot deactivate yourself")
        u.is_active = body.is_active
    db.commit()
    audit(db, admin, "user.update", str(uid), role=body.role, is_active=body.is_active)
    return _user_out(u)
