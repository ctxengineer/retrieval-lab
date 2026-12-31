"""Failures callers can distinguish without parsing diagnostic messages."""


class RetrievalLabError(Exception):
    """Base class for expected domain errors."""


class ConfigurationError(RetrievalLabError, ValueError):
    """Invalid procedure or connection settings."""


class DatasetError(RetrievalLabError, ValueError):
    """The dataset is unavailable or invalid."""


class ArtifactError(RetrievalLabError, ValueError):
    """A saved execution cannot be identified, read or published."""


class ModelLoadError(RetrievalLabError):
    """An inference model could not be initialized."""


class StorageError(RetrievalLabError):
    """The database is unavailable or missing a required capability."""
