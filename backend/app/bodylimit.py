"""Reject oversized request bodies before a route reads them (413).

JSON bodies are capped at MAX_JSON_BODY_BYTES; multipart uploads at MAX_UPLOAD_BYTES plus room
for the form fields (the upload route then checks the file itself). The declared
`Content-Length` is checked first; chunked bodies without one are counted as they arrive.
"""

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

MULTIPART_OVERHEAD = 64 * 1024


class BodySizeLimit:
    def __init__(self, app: ASGIApp, json_limit: int, upload_limit: int) -> None:
        self.app = app
        self.json_limit = json_limit
        self.upload_limit = upload_limit + MULTIPART_OVERHEAD
        self.upload_message = f"File is larger than {upload_limit // (1024 * 1024)} MB."
        self.json_message = f"The request is larger than {json_limit // 1024} KB."

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        content_type = headers.get(b"content-type", b"").decode("latin-1").lower()
        multipart = content_type.startswith("multipart/")
        limit = self.upload_limit if multipart else self.json_limit
        message_text = self.upload_message if multipart else self.json_message
        declared = headers.get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            await _reject(send, message_text)
            return

        received = 0
        started = rejected = False

        async def counted_receive() -> Message:
            # Over the limit: answer 413 now and tell the app the client left. Raising here
            # wouldn't work: FastAPI turns errors while reading a body into a 400.
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    if not started:
                        await _reject(send, message_text)
                    rejected = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if rejected:
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        await self.app(scope, counted_receive, guarded_send)


async def _reject(send: Send, message: str) -> None:
    body = json.dumps({"detail": message}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
