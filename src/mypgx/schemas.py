"""Table schemas for every warehouse table (Phase 1).

Each schema pins the mandatory provenance columns — ``source``, ``population``,
``is_imputed``, ``source_url``, ``retrieved_date`` — so that no frequency can
enter the pipeline without saying where it came from.
"""

from __future__ import annotations
