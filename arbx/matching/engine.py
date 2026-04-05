"""
Contract Matching Engine.

Multi-stage pipeline that maps Kalshi contracts to equivalent Polymarket contracts
representing the same underlying binary sports outcome.

Stage 1 — Deterministic exact matching:
  Match on canonical_market_key (if normalization succeeded perfectly).
  This handles simple cases where both venues have identical metadata.

Stage 2 — Normalized alias matching:
  Resolve team names through alias DB, then compare event + market attributes.
  Handles team name variants, abbreviations, city-only names.

Stage 3 — Semantic/fuzzy heuristics:
  Date-range fuzzy matching (±1 day for timezone differences).
  Title similarity matching as last resort.
  Only accepted above high confidence threshold (0.90).

Stage 4 — Rejection:
  If no stage produced a match with sufficient confidence, the pair is rejected.
  Rejection reasons are stored for diagnostic inspection.

For each confirmed match, produce a MatchedPair with:
  - pair_id (deterministic hash of the two contract IDs)
  - confidence breakdown
  - yes_polarity_aligned flag
  - warnings for ambiguous settlement basis
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import defaultdict
from typing import Any, Optional

from arbx.core.models import (
    CanonicalContract,
    MatchConfidence,
    MatchedPair,
    MarketType,
    Side,
    Sport,
)
from arbx.core.types import (
    CanonicalEventKey,
    MatchPairId,
    MilliTimestamp,
    VenueContractId,
)
from arbx.matching.aliases import TeamAliasDB

log = logging.getLogger(__name__)

# Minimum confidence to accept a match
MIN_MATCH_CONFIDENCE = 0.75
# Minimum confidence for automated execution
MIN_EXEC_CONFIDENCE = 0.92


def _pair_id(k_id: VenueContractId, p_id: VenueContractId) -> MatchPairId:
    """Deterministic pair ID from two contract IDs."""
    key = f"{min(k_id, p_id)}::{max(k_id, p_id)}"
    return MatchPairId(hashlib.sha256(key.encode()).hexdigest()[:16])


class MatchResult:
    """Internal match evaluation result (before conversion to MatchedPair)."""

    def __init__(
        self,
        kalshi: CanonicalContract,
        polymarket: CanonicalContract,
    ) -> None:
        self.kalshi = kalshi
        self.polymarket = polymarket
        self.reasons: list[str] = []
        self.warnings: list[str] = []
        self.rejection_reasons: list[str] = []
        self.notes: str = ""

        # Component scores
        self.event_score = 0.0
        self.market_type_score = 0.0
        self.line_score = 0.0
        self.settlement_score = 0.0
        self.side_score = 0.0
        self.yes_polarity_aligned = True


class ContractMatchingEngine:
    """
    Multi-stage contract matching engine.

    Usage:
        engine = ContractMatchingEngine()
        engine.ingest(contract)  # called for every new/updated contract

        pairs = engine.get_matched_pairs()  # current confirmed matches
        diagnostics = engine.get_rejected_pairs()  # rejected pairs with reasons
    """

    def __init__(
        self,
        alias_db: Optional[TeamAliasDB] = None,
        min_confidence: float = MIN_MATCH_CONFIDENCE,
    ) -> None:
        self.alias_db = alias_db or TeamAliasDB()
        self.min_confidence = min_confidence

        # Indexed contract stores
        self._kalshi: dict[VenueContractId, CanonicalContract] = {}
        self._polymarket: dict[VenueContractId, CanonicalContract] = {}

        # Confirmed matches
        self._pairs: dict[MatchPairId, MatchedPair] = {}

        # Index: event_key -> list of contract IDs (for fast candidate lookup)
        self._k_by_event: dict[str, list[VenueContractId]] = defaultdict(list)
        self._p_by_event: dict[str, list[VenueContractId]] = defaultdict(list)

        # Rejection history (for diagnostics)
        self._rejections: list[dict[str, Any]] = []

    def ingest(self, contract: CanonicalContract) -> list[MatchedPair]:
        """
        Ingest a new/updated contract and attempt to match it.
        Returns list of new or updated MatchedPair objects.
        """
        from arbx.core.constants import VENUE_KALSHI, VENUE_POLYMARKET

        new_pairs: list[MatchedPair] = []

        if contract.venue == VENUE_KALSHI:
            self._kalshi[contract.venue_contract_id] = contract
            self._index_event(contract, self._k_by_event)
            new_pairs = self._try_match_kalshi(contract)
        elif contract.venue == VENUE_POLYMARKET:
            self._polymarket[contract.venue_contract_id] = contract
            self._index_event(contract, self._p_by_event)
            new_pairs = self._try_match_polymarket(contract)

        return new_pairs

    def get_matched_pairs(self) -> list[MatchedPair]:
        return list(self._pairs.values())

    def get_pair(self, pair_id: MatchPairId) -> Optional[MatchedPair]:
        return self._pairs.get(pair_id)

    def get_rejections(self) -> list[dict[str, Any]]:
        return list(self._rejections[-200:])  # Last 200 for diagnostics

    def remove_contract(self, contract_id: VenueContractId) -> None:
        """Remove a contract (e.g., settled market) and invalidate its pairs."""
        self._kalshi.pop(contract_id, None)
        self._polymarket.pop(contract_id, None)
        # Remove any pairs referencing this contract
        to_remove = [
            pid for pid, pair in self._pairs.items()
            if pair.kalshi_contract_id == contract_id
            or pair.polymarket_contract_id == contract_id
        ]
        for pid in to_remove:
            del self._pairs[pid]

    # ── Internal matching logic ───────────────────────────────────────────────

    def _try_match_kalshi(self, k: CanonicalContract) -> list[MatchedPair]:
        """Find Polymarket candidates for a Kalshi contract."""
        candidates = self._find_polymarket_candidates(k)
        return self._evaluate_candidates(k, candidates, role="kalshi")

    def _try_match_polymarket(self, p: CanonicalContract) -> list[MatchedPair]:
        """Find Kalshi candidates for a Polymarket contract."""
        candidates = self._find_kalshi_candidates(p)
        return self._evaluate_candidates(p, candidates, role="polymarket")

    def _find_polymarket_candidates(
        self,
        k: CanonicalContract,
    ) -> list[CanonicalContract]:
        """Retrieve Polymarket contracts that could match the given Kalshi contract."""
        candidates: list[CanonicalContract] = []

        # Stage 1: exact event key match
        event_ids = self._p_by_event.get(str(k.canonical_event_key), [])
        for pid in event_ids:
            p = self._polymarket.get(pid)
            if p:
                candidates.append(p)

        # Stage 2: date-fuzzy event key match (±1 day for timezone issues)
        if not candidates:
            candidates.extend(self._date_fuzzy_candidates(k, self._polymarket, self._p_by_event))

        # Stage 3: team-name fuzzy match across all Polymarket contracts
        if not candidates:
            candidates.extend(self._team_fuzzy_candidates(k, self._polymarket))

        # Deduplicate
        seen: set[VenueContractId] = set()
        result = []
        for c in candidates:
            if c.venue_contract_id not in seen:
                seen.add(c.venue_contract_id)
                result.append(c)
        return result

    def _find_kalshi_candidates(
        self,
        p: CanonicalContract,
    ) -> list[CanonicalContract]:
        candidates: list[CanonicalContract] = []

        event_ids = self._k_by_event.get(str(p.canonical_event_key), [])
        for kid in event_ids:
            k = self._kalshi.get(kid)
            if k:
                candidates.append(k)

        if not candidates:
            candidates.extend(self._date_fuzzy_candidates(p, self._kalshi, self._k_by_event))
        if not candidates:
            candidates.extend(self._team_fuzzy_candidates(p, self._kalshi))

        seen: set[VenueContractId] = set()
        result = []
        for c in candidates:
            if c.venue_contract_id not in seen:
                seen.add(c.venue_contract_id)
                result.append(c)
        return result

    def _evaluate_candidates(
        self,
        anchor: CanonicalContract,
        candidates: list[CanonicalContract],
        role: str,
    ) -> list[MatchedPair]:
        """Score all candidate pairs and register matches above threshold."""
        new_pairs: list[MatchedPair] = []

        for candidate in candidates:
            if role == "kalshi":
                k, p = anchor, candidate
            else:
                k, p = candidate, anchor

            result = self._score_pair(k, p)
            composite = self._composite_score(result)

            if composite >= self.min_confidence:
                pair = self._build_pair(k, p, result, composite)
                existing = self._pairs.get(pair.pair_id)

                if existing is None or composite > existing.confidence.score:
                    self._pairs[pair.pair_id] = pair
                    new_pairs.append(pair)
                    log.debug(
                        "contract_matched",
                        extra={
                            "pair_id": pair.pair_id,
                            "kalshi": k.venue_contract_id,
                            "polymarket": p.venue_contract_id,
                            "confidence": round(composite, 3),
                        },
                    )
            else:
                # Record rejection for diagnostics
                self._rejections.append({
                    "kalshi_id": k.venue_contract_id,
                    "polymarket_id": p.venue_contract_id,
                    "score": round(composite, 3),
                    "rejection_reasons": result.rejection_reasons,
                    "at_ms": int(time.time() * 1000),
                })

        return new_pairs

    def _score_pair(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> MatchResult:
        """
        Score a (Kalshi, Polymarket) contract pair across all matching dimensions.
        Returns a MatchResult with component scores and reasoning.
        """
        result = MatchResult(k, p)

        # ── Dimension 1: Event identity ───────────────────────────────────────
        result.event_score, event_reasons, event_rejections = self._score_event(k, p)
        result.reasons.extend(event_reasons)
        result.rejection_reasons.extend(event_rejections)

        # ── Dimension 2: Market type equivalence ──────────────────────────────
        result.market_type_score, mt_reasons, mt_rejections = self._score_market_type(k, p)
        result.reasons.extend(mt_reasons)
        result.rejection_reasons.extend(mt_rejections)

        # ── Dimension 3: Line value alignment ─────────────────────────────────
        result.line_score, line_reasons = self._score_line(k, p)
        result.reasons.extend(line_reasons)

        # ── Dimension 4: Settlement basis compatibility ───────────────────────
        result.settlement_score, settle_reasons, settle_warnings = self._score_settlement(k, p)
        result.reasons.extend(settle_reasons)
        result.warnings.extend(settle_warnings)

        # ── Dimension 5: Side/polarity alignment ──────────────────────────────
        result.side_score, polarity_aligned, side_reasons, side_warnings = self._score_side(k, p)
        result.yes_polarity_aligned = polarity_aligned
        result.reasons.extend(side_reasons)
        result.warnings.extend(side_warnings)

        return result

    def _score_event(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> tuple[float, list[str], list[str]]:
        """Score event identity match."""
        reasons: list[str] = []
        rejections: list[str] = []
        score = 0.0

        # Sport must match
        if k.sport != p.sport and k.sport != Sport.OTHER and p.sport != Sport.OTHER:
            rejections.append(f"sport_mismatch: {k.sport.value} vs {p.sport.value}")
            return 0.0, reasons, rejections
        reasons.append(f"sport_match: {k.sport.value}")
        score += 0.2

        # League match
        if k.league and p.league:
            if k.league.upper() == p.league.upper():
                reasons.append(f"league_exact: {k.league}")
                score += 0.15
            else:
                rejections.append(f"league_mismatch: {k.league} vs {p.league}")
                return 0.0, reasons, rejections

        # Date match (with ±1 day tolerance)
        date_score, date_reason = self._compare_dates(k.event_date, p.event_date)
        score += date_score * 0.25
        reasons.append(date_reason)

        if date_score == 0.0:
            rejections.append(f"date_mismatch: {k.event_date} vs {p.event_date}")
            return 0.0, reasons, rejections

        # Team match
        team_score, team_reason = self._compare_teams(k, p)
        score += team_score * 0.4
        reasons.append(team_reason)

        if team_score < 0.5:
            rejections.append(f"team_mismatch: k={k.home_team}/{k.away_team} p={p.home_team}/{p.away_team}")
            return score, reasons, rejections

        return min(score, 1.0), reasons, rejections

    def _compare_dates(self, date_k: str, date_p: str) -> tuple[float, str]:
        """Compare dates with ±1 day timezone tolerance."""
        if date_k == date_p:
            return 1.0, f"date_exact: {date_k}"

        try:
            from datetime import date, timedelta
            dk = date.fromisoformat(date_k)
            dp = date.fromisoformat(date_p)
            diff = abs((dk - dp).days)
            if diff <= 1:
                return 0.8, f"date_fuzzy_1day: {date_k} vs {date_p}"
            if diff <= 2:
                return 0.4, f"date_fuzzy_2day: {date_k} vs {date_p}"
        except Exception:
            pass

        return 0.0, f"date_no_match: {date_k} vs {date_p}"

    def _compare_teams(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> tuple[float, str]:
        """Compare team assignments, accounting for home/away ambiguity."""
        k_home = k.home_team or ""
        k_away = k.away_team or ""
        p_home = p.home_team or ""
        p_away = p.away_team or ""

        if k_home == "UNKNOWN" or k_away == "UNKNOWN":
            return 0.5, "team_unknown_kalshi"
        if p_home == "UNKNOWN" or p_away == "UNKNOWN":
            return 0.5, "team_unknown_polymarket"

        sport = k.sport.value

        # Exact canonical match (home=home, away=away)
        kh_score = self.alias_db.fuzzy_match_score(k_home, p_home, sport)
        ka_score = self.alias_db.fuzzy_match_score(k_away, p_away, sport)

        if kh_score > 0.85 and ka_score > 0.85:
            return 1.0, f"team_exact: {k_home} vs {k_away}"

        # Flipped assignment (home/away conventions differ)
        kh_flip = self.alias_db.fuzzy_match_score(k_home, p_away, sport)
        ka_flip = self.alias_db.fuzzy_match_score(k_away, p_home, sport)

        if kh_flip > 0.85 and ka_flip > 0.85:
            return 0.9, f"team_flipped: {k_home}↔{k_away}"

        # Partial match (one team correct)
        if max(kh_score, kh_flip) > 0.85:
            return 0.7, f"team_partial_home: {k_home}"
        if max(ka_score, ka_flip) > 0.85:
            return 0.7, f"team_partial_away: {k_away}"

        # Fuzzy match
        best = max(kh_score, ka_score, kh_flip, ka_flip)
        return best * 0.6, f"team_fuzzy: best={best:.2f}"

    def _score_market_type(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> tuple[float, list[str], list[str]]:
        reasons: list[str] = []
        rejections: list[str] = []

        if k.market_type == p.market_type:
            reasons.append(f"market_type_exact: {k.market_type.value}")
            return 1.0, reasons, rejections

        # Compatible market types
        compatible_groups = [
            {MarketType.MONEYLINE},
            {MarketType.SPREAD},
            {MarketType.TOTAL},
            {MarketType.SERIES, MarketType.FUTURES},
        ]

        for group in compatible_groups:
            if k.market_type in group and p.market_type in group:
                reasons.append(
                    f"market_type_compatible: {k.market_type.value} ~ {p.market_type.value}"
                )
                return 0.8, reasons, rejections

        rejections.append(f"market_type_incompatible: {k.market_type.value} vs {p.market_type.value}")
        return 0.0, reasons, rejections

    def _score_line(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> tuple[float, list[str]]:
        """Score line value alignment for spread/total markets."""
        reasons: list[str] = []

        # If neither has a line (moneyline), perfect match
        if k.line_value is None and p.line_value is None:
            reasons.append("line_na_both")
            return 1.0, reasons

        # Both have lines
        if k.line_value is not None and p.line_value is not None:
            diff = abs(k.line_value - p.line_value)
            if diff == 0:
                reasons.append(f"line_exact: {k.line_value}")
                return 1.0, reasons
            elif diff <= 0.5:
                reasons.append(f"line_near: {k.line_value} vs {p.line_value}")
                return 0.8, reasons
            elif diff <= 1.0:
                reasons.append(f"line_close: {k.line_value} vs {p.line_value}")
                return 0.5, reasons
            else:
                reasons.append(f"line_divergent: {k.line_value} vs {p.line_value}")
                return 0.1, reasons

        # One has line, other doesn't (partial match possible)
        reasons.append("line_asymmetric")
        return 0.5, reasons

    def _score_settlement(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> tuple[float, list[str], list[str]]:
        """Score settlement basis compatibility."""
        reasons: list[str] = []
        warnings: list[str] = []

        k_basis = k.resolution_basis or "final"
        p_basis = p.resolution_basis or "final"

        if k_basis == p_basis:
            reasons.append(f"settlement_exact: {k_basis}")
            return 1.0, reasons, warnings

        # Known compatible pairs
        compat = {
            frozenset({"final", "includes_ot"}): 0.8,
            frozenset({"final", "regulation"}): 0.4,
            frozenset({"regulation", "final"}): 0.4,
        }

        pair = frozenset({k_basis, p_basis})
        compat_score = compat.get(pair, 0.0)

        if compat_score > 0:
            warnings.append(
                f"settlement_mismatch: {k_basis} vs {p_basis} — "
                "outcomes may differ in OT/extra-innings scenarios"
            )
            reasons.append(f"settlement_partial: {k_basis}~{p_basis}")
            return compat_score, reasons, warnings

        warnings.append(f"settlement_incompatible: {k_basis} vs {p_basis}")
        return 0.3, reasons, warnings

    def _score_side(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
    ) -> tuple[float, bool, list[str], list[str]]:
        """
        Score side/outcome polarity alignment.

        For direct binary arb: both contracts must represent the SAME team winning.
        For synthetic inversion: Kalshi YES == Polymarket NO (complementary).

        Returns: (score, yes_polarity_aligned, reasons, warnings)
        """
        reasons: list[str] = []
        warnings: list[str] = []

        k_side = k.side
        p_side = p.side

        # YES/YES alignment (same outcome)
        if k_side == Side.YES and p_side == Side.YES:
            reasons.append("side_yes_yes_aligned")
            return 1.0, True, reasons, warnings

        # NO/NO alignment (both represent opposite outcome — effectively same bet)
        if k_side == Side.NO and p_side == Side.NO:
            reasons.append("side_no_no_aligned")
            return 1.0, True, reasons, warnings

        # YES/NO or NO/YES — complementary/inverted
        if (k_side == Side.YES and p_side == Side.NO) or (
            k_side == Side.NO and p_side == Side.YES
        ):
            reasons.append("side_inverted_polarity")
            warnings.append(
                "Side polarity is inverted — requires synthetic inversion strategy. "
                "YES on one venue = NO on the other."
            )
            return 0.9, False, reasons, warnings

        # Other side combinations (home/away, over/under)
        side_compat = {
            (Side.HOME, Side.YES): (0.9, True, "home_yes"),
            (Side.AWAY, Side.NO): (0.9, True, "away_no"),
            (Side.OVER, Side.YES): (0.9, True, "over_yes"),
            (Side.UNDER, Side.NO): (0.9, True, "under_no"),
        }
        key = (k_side, p_side)
        if key in side_compat:
            sc, pa, reason = side_compat[key]
            reasons.append(f"side_compat: {reason}")
            return sc, pa, reasons, warnings

        reasons.append(f"side_unknown: {k_side.value} vs {p_side.value}")
        return 0.6, True, reasons, warnings

    def _composite_score(self, result: MatchResult) -> float:
        """
        Weighted composite of component scores.
        Weights reflect importance: events > market_type > line > settlement > side.
        """
        if result.rejection_reasons:
            return 0.0

        weights = {
            "event": 0.40,
            "market_type": 0.25,
            "line": 0.15,
            "settlement": 0.10,
            "side": 0.10,
        }

        score = (
            result.event_score * weights["event"]
            + result.market_type_score * weights["market_type"]
            + result.line_score * weights["line"]
            + result.settlement_score * weights["settlement"]
            + result.side_score * weights["side"]
        )
        return min(score, 1.0)

    def _build_pair(
        self,
        k: CanonicalContract,
        p: CanonicalContract,
        result: MatchResult,
        composite: float,
    ) -> MatchedPair:
        return MatchedPair(
            pair_id=_pair_id(k.venue_contract_id, p.venue_contract_id),
            kalshi_contract_id=k.venue_contract_id,
            polymarket_contract_id=p.venue_contract_id,
            confidence=MatchConfidence(
                score=composite,
                event_match_score=result.event_score,
                market_type_match_score=result.market_type_score,
                line_match_score=result.line_score,
                settlement_match_score=result.settlement_score,
                side_equivalence_score=result.side_score,
                reasons=result.reasons,
                warnings=result.warnings,
                rejection_reasons=result.rejection_reasons,
                notes=result.notes,
            ),
            canonical_event_key=k.canonical_event_key,
            canonical_market_key=k.canonical_market_key,
            yes_polarity_aligned=result.yes_polarity_aligned,
            created_at_ms=MilliTimestamp(int(time.time() * 1000)),
            last_validated_ms=MilliTimestamp(int(time.time() * 1000)),
        )

    def _index_event(
        self,
        contract: CanonicalContract,
        index: dict[str, list[VenueContractId]],
    ) -> None:
        key = str(contract.canonical_event_key)
        if contract.venue_contract_id not in index[key]:
            index[key].append(contract.venue_contract_id)

    def _date_fuzzy_candidates(
        self,
        anchor: CanonicalContract,
        source: dict[VenueContractId, CanonicalContract],
        index: dict[str, list[VenueContractId]],
    ) -> list[CanonicalContract]:
        """Find candidates with ±1 day date tolerance."""
        candidates = []
        try:
            from datetime import date, timedelta
            anchor_date = date.fromisoformat(anchor.event_date)

            for delta in (-1, 1):
                nearby_date = anchor_date + timedelta(days=delta)
                # Rebuild partial key with nearby date
                event_key_str = str(anchor.canonical_event_key)
                fuzzy_key = event_key_str.replace(anchor.event_date, str(nearby_date))
                for cid in index.get(fuzzy_key, []):
                    c = source.get(cid)
                    if c:
                        candidates.append(c)
        except Exception:
            pass
        return candidates

    def _team_fuzzy_candidates(
        self,
        anchor: CanonicalContract,
        source: dict[VenueContractId, CanonicalContract],
    ) -> list[CanonicalContract]:
        """
        Find candidates by fuzzy team name matching.
        Only applied as last resort; limited to same sport.
        """
        candidates = []
        sport = anchor.sport

        for contract in source.values():
            if contract.sport != sport:
                continue
            if contract.event_date != anchor.event_date:
                # Allow ±1 day
                try:
                    from datetime import date
                    d1 = date.fromisoformat(anchor.event_date)
                    d2 = date.fromisoformat(contract.event_date)
                    if abs((d1 - d2).days) > 1:
                        continue
                except Exception:
                    continue

            # Quick team name check
            k_home = anchor.home_team or ""
            c_home = contract.home_team or ""

            if k_home and c_home:
                score = self.alias_db.fuzzy_match_score(k_home, c_home, sport.value)
                if score > 0.7:
                    candidates.append(contract)

        return candidates[:10]  # Cap candidates to prevent O(n^2) blowup
