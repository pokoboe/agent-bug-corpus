from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, EmailStr

UserRole = Literal["editor", "moderator"]
AllowlistStatus = Literal["pending", "approved", "rejected"]


class User(BaseModel):
    """Auth identity (mirror of auth.users)."""

    id: UUID
    email: EmailStr
    created_at: datetime


class UserProfile(BaseModel):
    """Row in `user_profiles` — editor/moderator metadata.

    `role` and `allowlist_status` are changed ONLY via service_role (moderator
    approval), never by the user. No quotas/billing — non-commercial archive.
    """

    id: UUID
    role: UserRole = "editor"
    allowlist_status: AllowlistStatus = "pending"
    display_name: str | None = None
    created_at: datetime
    updated_at: datetime
