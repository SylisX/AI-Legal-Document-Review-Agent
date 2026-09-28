import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "application.jsonl"


# ------------------------------------------------------------
# JSON Formatter
# ------------------------------------------------------------

class JSONFormatter(logging.Formatter):
    """
    Converts standard Python log records into JSON objects.
    """

    def format(self, record: logging.LogRecord) -> str:

        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Optional structured fields
        if hasattr(record, "event"):
            log_entry["event"] = record.event

        if hasattr(record, "component"):
            log_entry["component"] = record.component

        if hasattr(record, "document_id"):
            log_entry["document_id"] = record.document_id

        if hasattr(record, "chunk_id"):
            log_entry["chunk_id"] = record.chunk_id

        if hasattr(record, "request_id"):
            log_entry["request_id"] = record.request_id

        if hasattr(record, "latency_ms"):
            log_entry["latency_ms"] = record.latency_ms

        if hasattr(record, "model"):
            log_entry["model"] = record.model

        if hasattr(record, "error_type"):
            log_entry["error_type"] = record.error_type

        # Include exception information when available
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False)


# ------------------------------------------------------------
# Logger creation
# ------------------------------------------------------------

def get_logger(name: str = "egl_r_hv") -> logging.Logger:
    """
    Create or retrieve the centralized project logger.
    """

    logger = logging.getLogger(name)

    # Prevent duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = JSONFormatter()

    # --------------------------------------------------------
    # Console handler
    # --------------------------------------------------------

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # --------------------------------------------------------
    # File handler
    # --------------------------------------------------------

    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# ------------------------------------------------------------
# Structured logging helper
# ------------------------------------------------------------

def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    *,
    event: str | None = None,
    component: str | None = None,
    document_id: str | None = None,
    chunk_id: str | None = None,
    request_id: str | None = None,
    latency_ms: float | None = None,
    model: str | None = None,
    error_type: str | None = None,
) -> None:
    """
    Write a structured JSON log event.
    """

    extra: dict[str, Any] = {}

    if event is not None:
        extra["event"] = event

    if component is not None:
        extra["component"] = component

    if document_id is not None:
        extra["document_id"] = document_id

    if chunk_id is not None:
        extra["chunk_id"] = chunk_id

    if request_id is not None:
        extra["request_id"] = request_id

    if latency_ms is not None:
        extra["latency_ms"] = latency_ms

    if model is not None:
        extra["model"] = model

    if error_type is not None:
        extra["error_type"] = error_type

    logger.log(
        level,
        message,
        extra=extra
    )


# ------------------------------------------------------------
# Default project logger
# ------------------------------------------------------------

logger = get_logger()


# ------------------------------------------------------------
# Example / self-test
# ------------------------------------------------------------

if __name__ == "__main__":

    log_event(
        logger,
        logging.INFO,
        "Structured logging system initialized",
        event="logging_initialized",
        component="system"
    )

    log_event(
        logger,
        logging.INFO,
        "Example document ingestion event",
        event="document_ingested",
        component="ingestion",
        document_id="example-document-001",
        latency_ms=125.4
    )

    log_event(
        logger,
        logging.INFO,
        "Example chunk processing event",
        event="chunk_created",
        component="parsing",
        document_id="example-document-001",
        chunk_id="example-chunk-001"
    )