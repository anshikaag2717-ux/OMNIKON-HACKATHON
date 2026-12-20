"""
Keeps the loaded model for the API and handles loading failures.

* Success is kept for the life of the process: the model is loaded once.
* Failure is not cached permanently: loading is retried, but no more often
  than every RETRY_SECONDS, so a broken deployment does not hit the disk (or
  the log) on every request, and restoring the artifact recovers the API
  without a restart.
* A lock makes concurrent requests share one loading attempt instead of
  each starting its own.
* A failure is logged with its traceback once; the same failure repeated on
  later retries is logged at DEBUG only. A different failure, and recovery,
  are logged again.
"""

import logging
import threading
import time

logger = logging.getLogger("student_root.api.model")

RETRY_SECONDS = 30.0


class ModelProvider:

    def __init__(self, loader, retry_seconds=RETRY_SECONDS, clock=time.monotonic):
        self._loader = loader
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._lock = threading.Lock()

        self._artifacts = None
        self._last_attempt = None
        self._last_failure = None   # "ExceptionType: message" of the latest failure
        self.attempts = 0

    def get(self):
        """The loaded artifacts, or None if they are unavailable right now."""

        artifacts = self._artifacts
        if artifacts is not None:
            return artifacts

        with self._lock:
            if self._artifacts is not None:      # loaded by another thread meanwhile
                return self._artifacts
            if self._last_attempt is not None and self.seconds_until_retry() > 0:
                return None
            return self._attempt()

    def seconds_until_retry(self):
        """Seconds before the next loading attempt is allowed (0 if allowed now)."""

        if self._artifacts is not None or self._last_attempt is None:
            return 0.0
        return max(0.0, self._retry_seconds - (self._clock() - self._last_attempt))

    def _attempt(self):
        self._last_attempt = self._clock()
        self.attempts += 1

        try:
            artifacts = self._loader()
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            if failure != self._last_failure:
                logger.error(
                    "Model artifacts could not be loaded; prediction endpoints return 503. "
                    "Retrying at most every %.0f s.", self._retry_seconds, exc_info=exc,
                )
            else:
                logger.debug("Model artifacts still unavailable (%s)", failure)
            self._last_failure = failure
            return None

        if self._last_failure is not None:
            logger.info("Model artifacts loaded after an earlier failure: model version %s", artifacts.version)
        else:
            logger.info("Model artifacts loaded: model version %s", artifacts.version)

        self._artifacts = artifacts
        self._last_failure = None
        return artifacts
