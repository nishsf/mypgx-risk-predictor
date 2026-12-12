"""Pydantic v2 request and response contracts (Phase 7).

Every response model carries ``disclaimer`` and ``data_mode``. No request model
accepts a patient identifier, date of birth or genotype: extra fields are
rejected outright as a deliberate privacy boundary.
"""

from __future__ import annotations
