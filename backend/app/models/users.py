import uuid
from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class AppUser(Base):
    """An account the API has seen: registered on its first authenticated request.

    Identity (email, name, sign-in methods) stays in Supabase Auth; this row holds only what
    the new-account limits need (`app/accounts.py`, `app/llm/usage.py`).
    """

    __tablename__ = "app_users"

    user_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True)
    # Indexed for the "new accounts in the last 24 h" count.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
