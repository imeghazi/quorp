"""
Legacy TSP encodings: the encodings as they were before the batch
decoders (commit 594ab1a), decoding one bitstring at a time. For
comparisons only: importing this package registers them in
TSPEncoding.from_name as "legacy_<name>" (e.g. "legacy_miller"); the
current encodings are unaffected.
"""

from .miller import LegacyMillerEncoding
from .lehmer import LegacyLehmerEncoding
from .gray_trotter import LegacyGrayTrotterEncoding
from .random import LegacyRandomTSP
from .group import LegacyGroupEncoding
from .truncated_group import LegacyTruncatedGroupEncoding

__all__ = [
    "LegacyMillerEncoding",
    "LegacyLehmerEncoding",
    "LegacyGrayTrotterEncoding",
    "LegacyRandomTSP",
    "LegacyGroupEncoding",
    "LegacyTruncatedGroupEncoding",
]
