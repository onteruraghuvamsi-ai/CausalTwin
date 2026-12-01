
import os
import base64
import hmac
import asyncio
import time

from collections import deque
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.routing import APIRoute

from main import app

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

DEMO_PASSWORD = os.environ["CAUSALTWIN_DEMO_PASSWORD"]

if not DEMO_PASSWORD.strip():
    raise RuntimeError("Demo password must not be empty")

EXPECTED_AUTH = "Basic " + base64.b64encode(
    f"judge:{DEMO_PASSWORD}".encode()
).decode()

MAX_REQUESTS = 20
RATE_WINDOW = 60

request_times = deque()
compute_lock = asyncio.Lock()


@app.middleware("http")
async def protect_cloud(request: Request, call_next):

    if request.url.path == "/api/health":
        return await call_next(request)

    supplied_auth = request.headers.get("authorization", "")

    if not hmac.compare_digest(
        supplied_auth.encode(),
        EXPECTED_AUTH.encode()
    ):
        return JSONResponse(
            status_code=401,
            content={"detail": "Demo authentication required"},
            headers={
                "WWW-Authenticate": 'Basic realm="CausalTwin Demo"',
                "Cache-Control": "no-store"
            }
        )

    if (
        request.method == "POST"
        and request.url.path.startswith("/api/")
    ):
        now = time.monotonic()

        while request_times and now - request_times[0] >= RATE_WINDOW:
            request_times.popleft()

        if len(request_times) >= MAX_REQUESTS:
            return JSONResponse(
                status_code=429,
                content={"detail": "Demo request limit reached"},
                headers={"Retry-After": "60"}
            )

        if compute_lock.locked():
            return JSONResponse(
                status_code=429,
                content={"detail": "AI engine is busy. Try again shortly."},
                headers={"Retry-After": "3"}
            )

        async with compute_lock:
            request_times.append(now)
            return await call_next(request)

    return await call_next(request)


app.router.routes[:] = [
    route
    for route in app.router.routes
    if not (
        isinstance(route, APIRoute)
        and route.path == "/"
        and "GET" in route.methods
    )
]

app.mount(
    "/",
    StaticFiles(directory=str(WEB_DIR), html=True),
    name="frontend"
)
