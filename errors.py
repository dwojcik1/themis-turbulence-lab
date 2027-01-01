"""
Errors that are expected. Each one says what went wrong and why, and its hint says what to do about it;
problem_text() puts both into words. Any other error is a bug: it is not caught on the way, and main() shows it as one.
"""


class DataError(ValueError):
    """The data cannot be loaded or analyzed, for a reason the user should read."""
    hint = "Choose another interval or product."

    def __init__(self, message: str, hint: str = ''):
        super().__init__(message)
        self.hint = hint or type(self).hint

    def about(self, label: str):
        """The same error with what it concerns in front: 'THEMIS D: no FGM data in this interval'."""
        return type(self)(f"{label}: {self}", self.hint)


class NoData(DataError):
    """The request is fine, but there are no such data."""
    hint = ("Choose another time or data rate. Data Availability on the Load Data page shows when this instrument "
            "has data.")


class Unreachable(DataError):
    """A data server did not answer."""
    hint = "Your request is fine. Try again in a few minutes; the server may be busy or under maintenance."


class DamagedFile(DataError):
    """A file could not be read."""
    hint = "The damaged copy is not kept. Load the data again to download a new one."


# What can go wrong while loading: a DataError, no network (the errors of requests are OSErrors), no disk space
LOAD_ERRORS = (DataError, OSError)
TOO_SHORT = "Load a longer interval or a higher data rate."


def explained(error: Exception, label: str = '') -> DataError:
    """One of LOAD_ERRORS as a DataError in plain words."""
    if not isinstance(error, DataError):
        from requests import exceptions as web
        if isinstance(error, web.HTTPError) and error.response is not None:
            error = Unreachable(f"the data server answered with error {error.response.status_code}")
        elif isinstance(error, web.Timeout):
            error = Unreachable("the data server did not answer in time")
        elif isinstance(error, web.InvalidJSONError):
            error = Unreachable("the answer of the data server could not be read")
        elif isinstance(error, web.RequestException):
            error = Unreachable("the data server could not be reached")
        else:
            error = DataError(f"the server of this app could not use its disk ({error.strerror or type(error).__name__})",
                              "Try again. If it happens again the disk is full: please report it.")
    return error.about(label) if label else error


def combined(causes: list, message: str = '') -> DataError:
    """One error for several causes. A server that did not answer counts first: the data may exist."""
    kind = next((k for k in (Unreachable, DamagedFile, NoData) if any(isinstance(c, k) for c in causes)), DataError)
    hint = next((c.hint for c in causes if isinstance(c, kind)), '')
    reasons = "; ".join(dict.fromkeys(map(str, causes)))
    return kind(f"{message} ({reasons})" if message else reasons, hint)


def _sentence(text: str) -> str:
    text = str(text).strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith(('.', '?', '!')) else ".")


def problem_text(what: str, causes) -> str:
    """causes: a DataError or a list of them."""
    causes = list(causes) if isinstance(causes, (list, tuple)) else [causes]
    why = [_sentence(c) for c in dict.fromkeys(map(str, causes))]
    fix = list(dict.fromkeys(c.hint for c in causes if isinstance(c, DataError)))
    return "\n\n".join(x for x in (
        f"**{what}**", "Why: " + why[0] if len(why) == 1 else "Why:\n" + "\n".join(f"- {w}" for w in why) if why else "",
        f"What to do: {' '.join(fix)}" if fix else "") if x)
