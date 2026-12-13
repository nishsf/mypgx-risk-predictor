"""FastAPI application factory and lifespan-scoped artifact loading (Phase 7).

Run it with::

    uvicorn mypgx.api.main:app --reload

and read ``/docs``.

What this service is, and is not
--------------------------------
It serves **population statistics**. Every probability it returns describes a
cohort, never a person. There is no patient identifier anywhere in the schema,
no request body is logged, and every request model sets ``extra="forbid"``, so a
client that posts an IC number, a date of birth or a genotype gets a 422 naming
the field rather than a 200 with the field quietly dropped. That is a deliberate
privacy boundary, documented in :mod:`mypgx.api.models` and in
``docs/assumptions.md`` A7.1.

Three middlewares, in the order they wrap the app
-------------------------------------------------
``CORSMiddleware``
    Restricted to localhost by default; override with ``MYPGX_CORS_ORIGINS`` in
    ``.env``.

Request logging
    Method, path, status and duration. **Never the body.** A request body here
    cannot contain a patient identifier, but logging bodies would make that
    guarantee depend on validation rather than on there being no log to leak.

Disclaimer enforcement
    Every 2xx JSON response is re-checked for ``disclaimer`` and ``data_mode``
    and **fails closed with a 500** when either is absent. The response models
    already require both; this catches the case the type system cannot — a new
    endpoint returning a bare ``dict``, or a model whose author made the field
    optional.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from mypgx.api.dependencies import (
    DrugNotFoundError,
    ServiceState,
    StateNotReadyError,
    build_state,
)
from mypgx.config import load_config
from mypgx.logging_utils import get_logger

__all__ = ["app", "create_app", "get_state"]

logger = get_logger("mypgx.api")

#: Fields every 2xx JSON object response must carry.
_REQUIRED_RESPONSE_FIELDS: tuple[str, ...] = ("disclaimer", "data_mode")

_DESCRIPTION = """
Population-level pharmacogenomic risk analytics for Malaysia's multi-ethnic
population, benchmarked against European reference cohorts.

**This service returns population statistics, never an individual genetic
diagnosis.** No endpoint accepts a patient identifier, a date of birth, an IC
number or a genotype; unknown request fields are rejected with a 422 rather than
ignored. Request bodies are never logged.

Every 2xx response carries the research disclaimer verbatim and the `data_mode`
the figures were computed under. On a fresh clone `data_mode` is `sample`, which
means **every number is synthetic** and describes the method rather than
Malaysia.
"""


def get_state(request: Request) -> ServiceState:
    """FastAPI dependency returning the startup-loaded service state.

    Parameters
    ----------
    request : fastapi.Request
        The incoming request.

    Returns
    -------
    ServiceState
        State loaded by the lifespan context manager.

    Raises
    ------
    StateNotReadyError
        If the lifespan never ran, which in practice means a test constructed
        the app without entering its context.
    """
    state = getattr(request.app.state, "service", None)
    if state is None:  # pragma: no cover - lifespan always runs under TestClient
        raise StateNotReadyError(
            "Service state is not loaded. The app must be used inside its lifespan "
            "context (TestClient(app) as client, or uvicorn)."
        )
    assert isinstance(state, ServiceState)
    return state


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the warehouse, cohorts and model once, before the first request.

    Parameters
    ----------
    application : fastapi.FastAPI
        The application being started.

    Yields
    ------
    None
        For the lifetime of the application.

    Notes
    -----
    Loading per request would be slow, but worse than slow: re-simulating the
    cohorts would let two identical requests return different probabilities,
    contradicting the project's reproducibility guarantee at its most visible
    surface.
    """
    configuration = getattr(application.state, "config", None) or load_config()
    application.state.service = build_state(configuration)
    logger.info(
        "API ready: mode=%s, cohorts=%s, model=%s",
        application.state.service.data_mode,
        sorted(application.state.service.cohorts),
        application.state.service.model_id or "none",
    )
    try:
        yield
    finally:
        application.state.service = None
        logger.info("API shut down")


def create_app(config_path: str | None = None) -> FastAPI:
    """Build the application.

    Parameters
    ----------
    config_path : str, optional
        Path to ``config.yaml``. Defaults to the usual resolution order, which
        includes the ``MYPGX_CONFIG`` environment variable.

    Returns
    -------
    fastapi.FastAPI
        The configured application, routers and middleware attached.
    """
    configuration = load_config(config_path) if config_path else load_config()

    application = FastAPI(
        title="MyPGx Risk Predictor API",
        version=configuration.version,
        description=_DESCRIPTION,
        lifespan=lifespan,
        contact={"name": "MyPGx Risk Predictor", "url": "https://example.invalid/mypgx"},
        license_info={"name": "MIT"},
    )
    application.state.config = configuration

    origins = [str(origin) for origin in configuration.get("api.cors_origins", [])]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    logger.info("CORS allow-list: %s", origins or "none")

    _register_middleware(application, configuration)
    _register_exception_handlers(application)
    _register_routers(application)
    return application


def _register_middleware(application: FastAPI, configuration: Any) -> None:
    """Attach request logging and disclaimer enforcement.

    Parameters
    ----------
    application : fastapi.FastAPI
        Application to attach to.
    configuration : Config
        Active configuration, for the enforcement switch and exempt paths.
    """
    exempt = {
        str(path) for path in configuration.get("api.disclaimer_exempt_paths", [])
    }
    fail_closed = bool(configuration.get("api.fail_on_missing_disclaimer", True))

    @application.middleware("http")
    async def _log_and_enforce(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Log the request, then verify the response carries its disclaimer."""
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000

        # Structured, and deliberately body-free: no request field of this API
        # can carry a patient identifier, and not logging bodies means that
        # guarantee does not rest on validation alone.
        logger.info(
            "request method=%s path=%s status=%d duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )

        if (
            200 <= response.status_code < 300
            and request.url.path not in exempt
            and response.headers.get("content-type", "").startswith("application/json")
        ):
            body = b"".join([section async for section in response.body_iterator])  # type: ignore[attr-defined]
            missing = _missing_disclaimer_fields(body)
            if missing:
                logger.error(
                    "Response from %s omits %s. Every 2xx body must carry the "
                    "research disclaimer and the data mode.",
                    request.url.path,
                    missing,
                )
                if fail_closed:
                    return JSONResponse(
                        status_code=500,
                        content={
                            "detail": (
                                f"Response from {request.url.path} omitted "
                                f"{missing}. Every 2xx response of this service "
                                "must carry the research disclaimer and the data "
                                "mode; serving one without them would publish a "
                                "clinical-looking number with its qualification "
                                "stripped off. This is a server-side defect."
                            )
                        },
                    )
            return Response(
                content=body,
                status_code=response.status_code,
                headers={
                    key: value
                    for key, value in response.headers.items()
                    if key.lower() != "content-length"
                },
                media_type=response.media_type,
            )
        return response


def _missing_disclaimer_fields(body: bytes) -> list[str]:
    """Names of the mandatory fields a JSON body does not carry.

    Parameters
    ----------
    body : bytes
        The serialised response body.

    Returns
    -------
    list of str
        Missing or empty mandatory fields. Empty for a body that is not a JSON
        object, since a list or scalar response carries no fields to check —
        and no endpoint of this service returns one.

    Examples
    --------
    >>> _missing_disclaimer_fields(b'{"disclaimer": "x", "data_mode": "sample"}')
    []
    >>> _missing_disclaimer_fields(b'{"data_mode": "sample"}')
    ['disclaimer']
    """
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):  # pragma: no cover - defensive
        return []
    if not isinstance(parsed, dict):
        return []
    return [
        field
        for field in _REQUIRED_RESPONSE_FIELDS
        if not str(parsed.get(field, "")).strip()
    ]


def _register_exception_handlers(application: FastAPI) -> None:
    """Map the service's own exceptions onto HTTP status codes.

    Parameters
    ----------
    application : fastapi.FastAPI
        Application to attach to.
    """

    @application.exception_handler(DrugNotFoundError)
    async def _unknown_drug(_: Request, exc: DrugNotFoundError) -> JSONResponse:
        """404 naming the closest vocabulary matches."""
        return JSONResponse(
            status_code=404,
            content={
                "detail": str(exc),
                "drug": exc.drug,
                "suggestions": exc.suggestions,
            },
        )

    @application.exception_handler(StateNotReadyError)
    async def _not_ready(_: Request, exc: StateNotReadyError) -> JSONResponse:
        """503 naming the pipeline command that would make the answer possible."""
        return JSONResponse(status_code=503, content={"detail": str(exc)})


def _register_routers(application: FastAPI) -> None:
    """Attach every router.

    Parameters
    ----------
    application : fastapi.FastAPI
        Application to attach to.
    """
    from mypgx.api.routers import policy, polypharmacy, predict

    application.include_router(predict.router)
    application.include_router(polypharmacy.router)
    application.include_router(policy.router)


#: The ASGI application, for ``uvicorn mypgx.api.main:app``.
app = create_app()
