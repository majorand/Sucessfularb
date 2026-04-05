"""
Core type aliases used throughout the ARBX system.
Using NewType for semantic clarity without runtime overhead.
"""

from __future__ import annotations

from typing import NewType

# Identifier types — prevent accidental misuse between ID domains
VenueMarketId = NewType("VenueMarketId", str)
VenueContractId = NewType("VenueContractId", str)
CanonicalEventKey = NewType("CanonicalEventKey", str)
CanonicalMarketKey = NewType("CanonicalMarketKey", str)
MatchPairId = NewType("MatchPairId", str)
OpportunityId = NewType("OpportunityId", str)
OrderId = NewType("OrderId", str)
PositionId = NewType("PositionId", str)

# Numeric types for readability
Probability = NewType("Probability", float)  # [0.0, 1.0]
BasisPoints = NewType("BasisPoints", float)   # e.g. 25 = 0.25%
Dollars = NewType("Dollars", float)           # USD notional
Cents = NewType("Cents", float)               # fractional cents precision
ContractPrice = NewType("ContractPrice", float)  # [0.0, 1.0] for binary

# Timestamp in nanoseconds since epoch (for latency measurement)
NanoTimestamp = NewType("NanoTimestamp", int)
# Timestamp in milliseconds since epoch (for quote age)
MilliTimestamp = NewType("MilliTimestamp", int)
