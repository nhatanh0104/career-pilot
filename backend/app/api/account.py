import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.accounts import delete_account_data
from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.llm.usage import CapPolicy, spent_today, user_tier
from app.models import AppUser, Document, Job
from app.ratelimit import ACCOUNT_LIMIT
from app.schemas.account import AccountOut
from app.supabase_admin import AdminError, AuthAdmin, get_auth_admin

logger = logging.getLogger(__name__)

router = APIRouter(tags=["account"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]
AppSettings = Annotated[Settings, Depends(get_settings)]


@router.get("/me")
def get_account(session: DbSession, user_id: UserId, settings: AppSettings) -> AccountOut:
    """The account's tier, today's AI spend against its cap, and its document/job counts."""
    policy = CapPolicy.from_settings(settings)
    tier = user_tier(session, user_id, policy)

    def count(model: type[Document] | type[Job]) -> int:
        return session.scalar(
            select(func.count()).select_from(model).where(model.user_id == user_id)
        )

    return AccountOut(
        user_id=user_id,
        created_at=session.scalar(select(AppUser.created_at).where(AppUser.user_id == user_id)),
        tier=tier,
        spent_today_usd=float(spent_today(session, user_id=user_id)),
        daily_cap_usd=policy.cap_for(tier),
        documents=count(Document),
        max_documents=settings.max_documents_per_user,
        jobs=count(Job),
        max_jobs=settings.max_jobs_per_user,
    )


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(ACCOUNT_LIMIT)])
def delete_account(
    request: Request,
    session: DbSession,
    user_id: UserId,
    settings: AppSettings,
    admin: Annotated[AuthAdmin | None, Depends(get_auth_admin)],
) -> Response:
    """Delete the account: all of its data, then its Supabase Auth user. The data is deleted
    in a transaction that commits only after Supabase confirms, so a failure leaves
    everything in place (502). Cost records stay, without the user id.

    Without the Supabase secret key: 503, except locally (`ENV=local`), where only the app
    data is deleted."""
    if admin is None and settings.env != "local":
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Account deletion is not set up on the server."
        )
    deleted = delete_account_data(session, user_id)
    if admin is not None:
        try:
            admin.delete_user(user_id)
        except AdminError as exc:
            session.rollback()
            logger.warning("account deletion failed: %s", exc)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "Couldn't delete the account right now. Try again."
            ) from exc
    try:
        session.commit()
    except Exception:
        # The auth user is gone but the data isn't: needs a manual cleanup (Sentry alert).
        logger.exception("account data left after the auth user was deleted: %s", user_id)
        raise
    # Its access token stays valid until it expires; a request with it registers anew.
    request.app.state.known_users.discard(user_id)
    logger.info("account deleted: %s", {k: v for k, v in deleted.items() if v})
    return Response(status_code=status.HTTP_204_NO_CONTENT)
