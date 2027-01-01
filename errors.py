"""
Errors that are expected and shown to the user. Any other error is a bug: it is not caught, so that it is seen.
"""


class DataError(ValueError):
    """The data cannot be loaded or analyzed, for a reason the user should read."""


# What can go wrong while loading: a DataError, no network (the errors of requests are OSErrors), no disk space
LOAD_ERRORS = (DataError, OSError)
