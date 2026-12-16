"""Typed errors and their JSON rendering for the rebar API.

The POST dispatcher must never drop a connection: every exception that
escapes a handler becomes a JSON body carrying the request id. The mapping
follows RFC 9110's status-code semantics - a storage failure the caller can
retry is 503, an explicit refusal is 409/422, and anything unexpected is 500
whose body says nothing about the exception itself.
"""
import errno

from run_ledger import LedgerUnavailable, take_failure

# A failed append or read of these shapes is worth retrying: the device is
# full, busy, read-only or gone. A FileExistsError or NotADirectoryError is a
# configuration mistake instead, so it stays a 500.
RETRYABLE_ERRNOS = frozenset({errno.EAGAIN, errno.EIO, errno.ENOMEM,
                             errno.ENOSPC, errno.EMFILE, errno.ENFILE,
                             errno.EDQUOT, errno.EROFS, errno.EACCES})


class ApiError(Exception):
    """An error with an explicit HTTP status and a stable machine code."""

    status = 500
    code = "internal_error"

    def __init__(self, message, status=None, code=None):
        super().__init__(message)
        if status is not None:
            self.status = status
        if code is not None:
            self.code = code


def error_body(message, code, request_id="", retryable=False):
    """The one error envelope every route answers with."""
    err = {"message": message, "code": code}
    if request_id:
        err["request_id"] = request_id
    if retryable:
        err["retryable"] = True
    return {"error": err}


def http_error(exc, request_id=""):
    """(status, JSON body) for an exception that escaped a handler."""
    if isinstance(exc, LedgerUnavailable):
        return 503, error_body(
            "the run ledger is unavailable; the run was not saved - retry",
            "ledger_unavailable", request_id, retryable=True)
    if isinstance(exc, ApiError):
        return exc.status, error_body(str(exc), exc.code, request_id,
                                      retryable=exc.status in (429, 503))
    if isinstance(exc, OSError) and exc.errno in RETRYABLE_ERRNOS:
        return 503, error_body("storage is unavailable - retry",
                               "storage_unavailable", request_id,
                               retryable=True)
    return 500, error_body("internal server error", "internal_error",
                           request_id)


def take_ledger_failure():
    """Drain this thread's last ledger failure, if any."""
    return take_failure()
