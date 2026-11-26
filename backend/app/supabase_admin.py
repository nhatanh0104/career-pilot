"""The one Supabase Auth admin call the API needs: deleting a user (`DELETE /me`).

Plain `httpx2`, like the Voyage client, so tests can swap in a fake. The secret key
(`sb_secret_…`) goes in `apikey` and, with the same value, in `Authorization`, which Supabase
accepts for secret keys.
"""

import uuid
from collections.abc import Iterator
from typing import Annotated, Protocol

import httpx2
from fastapi import Depends

from app.config import Settings, get_settings


class AdminError(Exception):
    """Supabase didn't confirm the deletion; the caller rolls back its own changes."""


class AuthAdmin(Protocol):
    def delete_user(self, user_id: uuid.UUID) -> None: ...


class SupabaseAdmin:
    def __init__(
        self,
        supabase_url: str,
        secret_key: str,
        timeout: float = 10.0,
        client: httpx2.Client | None = None,
    ) -> None:
        self._client = client or httpx2.Client(
            base_url=supabase_url.rstrip("/") + "/auth/v1", timeout=timeout
        )
        self._headers = {"apikey": secret_key, "Authorization": f"Bearer {secret_key}"}

    def delete_user(self, user_id: uuid.UUID) -> None:
        try:
            response = self._client.delete(f"/admin/users/{user_id}", headers=self._headers)
        except (httpx2.TimeoutException, httpx2.TransportError) as exc:
            raise AdminError(f"Supabase admin API unreachable: {type(exc).__name__}") from exc
        # 404: already gone (e.g. a retry after a commit that failed); nothing left to delete.
        if response.status_code == 404:
            return
        if response.is_error:
            raise AdminError(f"Supabase admin API returned {response.status_code}")

    def close(self) -> None:
        self._client.close()


def get_auth_admin(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Iterator[AuthAdmin | None]:
    """FastAPI dependency: `None` without `SUPABASE_URL` + `SUPABASE_SECRET_KEY`."""
    key = settings.supabase_secret_key.get_secret_value()
    if not settings.supabase_url or not key:
        yield None
        return
    admin = SupabaseAdmin(settings.supabase_url, key, settings.supabase_admin_timeout_s)
    try:
        yield admin
    finally:
        admin.close()
