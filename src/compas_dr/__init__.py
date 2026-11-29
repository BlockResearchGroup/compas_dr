from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _distribution_version

__all__ = ["__version__"]

try:
    __version__ = _distribution_version("compas_dr")
except _PackageNotFoundError:
    # A source checkout without an installation has no distribution metadata.
    __version__ = "0+unknown"
