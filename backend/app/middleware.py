"""App-wide middleware and CORS helpers.

`request_id_middleware` attaches a best-effort unique request id and a
response-time header to every response, helping correlate logs with client
requests during debugging.
"""

import time, uuid, logging
from typing import Callable
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("uvicorn.error")

def setup_cors(app):
    """Allow all origins by default (sane for local dev).

    Consider restricting origins in production deployments.
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

async def request_id_middleware(request: Request, call_next: Callable):
    """Attach `x-request-id` and `x-response-time-ms` headers to responses.

    On unhandled exceptions, returns a minimal JSON error body.
    """
    rid = request.headers.get("x-request-id") or str(uuid.uuid4())
    start = time.time()
    try:
        response = await call_next(request)
    except Exception as e:
        logger.exception("Unhandled error: %s", e)
        response = JSONResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Unexpected error", "request_id": rid}}
        )
    dur = int((time.time() - start) * 1000)
    response.headers["x-request-id"] = rid
    response.headers["x-response-time-ms"] = str(dur)
    return response
