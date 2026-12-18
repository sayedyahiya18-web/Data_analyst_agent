from fastapi import Depends
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import User
from ..security import get_current_user, require_role

DB = Depends(get_db)
CurrentUser = Depends(get_current_user)
Analyst = Depends(require_role("analyst"))
Admin = Depends(require_role("admin"))

__all__ = ["DB", "CurrentUser", "Analyst", "Admin", "Session", "User"]
