"""Extract, transform and load: PharmGKB, CPIC, AFND, gnomAD and DOSM inputs.

No module in this package fetches anything over the network. Raw sources are
downloaded manually by a human following ``data/raw/README.md``; the only
automation here is checksum verification and schema validation of files already
on disk.
"""

from __future__ import annotations
