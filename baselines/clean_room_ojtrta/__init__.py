"""Independent clean-room OJTRTA scaffold.

This package implements only equations and causal ordering available in the
locally archived publisher-layout article and author-v2 source.  It does not
contain, import, or execute author code.  Formal curve alignment and the
60-cell comparison remain hard-blocked until the protocol gate returns zero.
"""

from .config import OJTRTAConfig, ProtocolGateError, load_config
from .solver import OJTRTASolver

__all__ = ["OJTRTAConfig", "OJTRTASolver", "ProtocolGateError", "load_config"]

