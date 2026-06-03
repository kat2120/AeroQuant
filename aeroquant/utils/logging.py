"""
aeroquant/utils/logging.py
──────────────────────────
Structured logging setup using structlog + rich.
Call configure_logging() once at startup in main.py.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import structlog
from rich.logging import RichHandler


def configure_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """
    Wire up structlog with a rich console renderer and optional file sink.

    Args:
        level:    Python log level string ("DEBUG", "INFO", "WARNING", "ERROR").
        log_file: Optional path to a rotating log file.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [
        RichHandler(
            rich_tracebacks=True,
            show_path=False,
            markup=True,
        )
    ]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        handlers.append(file_handler)

    logging.basicConfig(
        level=log_level,
        handlers=handlers,
        format="%(message)s",
        datefmt="[%X]",
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a named structlog logger."""
    return structlog.get_logger(name)
