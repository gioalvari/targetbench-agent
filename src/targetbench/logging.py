"""Project logging configuration."""

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a project logger with a minimal default handler.

    Parameters
    ----------
    name : str
        Logger name, usually ``__name__``.

    Returns
    -------
    logging.Logger
        Logger writing ``LEVEL name: message`` lines to stderr.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
