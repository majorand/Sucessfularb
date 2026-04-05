"""Unit tests for team alias database."""
import pytest
from arbx.matching.aliases import TeamAliasDB


@pytest.fixture
def db():
    return TeamAliasDB()


class TestNBATeamResolution:
    def test_exact_full_name(self, db):
        assert db.resolve("los angeles lakers", "nba") == "LA Lakers"

    def test_abbreviation(self, db):
        assert db.resolve("LAL", "nba") == "LA Lakers"

    def test_mascot_only(self, db):
        assert db.resolve("Lakers", "nba") == "LA Lakers"

    def test_city_only_la(self, db):
        assert db.resolve("LA", "nba") == "LA Lakers"

    def test_celtics(self, db):
        assert db.resolve("BOS", "nba") == "Boston Celtics"
        assert db.resolve("celtics", "nba") == "Boston Celtics"
        assert db.resolve("Boston", "nba") == "Boston Celtics"

    def test_golden_state(self, db):
        assert db.resolve("GSW", "nba") == "Golden State Warriors"
        assert db.resolve("warriors", "nba") == "Golden State Warriors"
        assert db.resolve("golden state", "nba") == "Golden State Warriors"

    def test_76ers(self, db):
        assert db.resolve("sixers", "nba") == "Philadelphia 76ers"
        assert db.resolve("PHI", "nba") == "Philadelphia 76ers"


class TestNFLTeamResolution:
    def test_patriots(self, db):
        assert db.resolve("NE", "nfl") == "New England Patriots"
        assert db.resolve("pats", "nfl") == "New England Patriots"
        assert db.resolve("New England Patriots", "nfl") == "New England Patriots"

    def test_chiefs(self, db):
        assert db.resolve("KC", "nfl") == "Kansas City Chiefs"
        assert db.resolve("chiefs", "nfl") == "Kansas City Chiefs"

    def test_raiders_relocated(self, db):
        # Should resolve historical names to current
        result = db.resolve("raiders", "nfl")
        assert "Raiders" in result

    def test_commanders_renamed(self, db):
        result = db.resolve("washington commanders", "nfl")
        assert "Commanders" in result


class TestMLBTeamResolution:
    def test_red_sox(self, db):
        assert db.resolve("BOS", "mlb") == "Boston Red Sox"
        assert db.resolve("red sox", "mlb") == "Boston Red Sox"
        assert db.resolve("redsox", "mlb") == "Boston Red Sox"

    def test_yankees(self, db):
        assert db.resolve("NYY", "mlb") == "New York Yankees"
        assert db.resolve("yankees", "mlb") == "New York Yankees"

    def test_guardians_renamed(self, db):
        assert db.resolve("cleveland indians", "mlb") == "Cleveland Guardians"


class TestFuzzyMatchScore:
    def test_identical_canonical(self, db):
        score = db.fuzzy_match_score("LA Lakers", "LA Lakers", "nba")
        assert score == 1.0

    def test_alias_to_canonical(self, db):
        score = db.fuzzy_match_score("LAL", "LA Lakers", "nba")
        assert score == 1.0  # Should resolve both to same canonical

    def test_different_teams_low_score(self, db):
        score = db.fuzzy_match_score("LA Lakers", "Boston Celtics", "nba")
        assert score < 0.5

    def test_similar_names(self, db):
        # These should still score differently
        score = db.fuzzy_match_score("LA Lakers", "LA Clippers", "nba")
        assert score < 0.8


class TestCanonicalNames:
    def test_nba_canonical_count(self, db):
        names = db.canonical_names("nba")
        assert len(names) >= 30  # 30 NBA teams

    def test_nfl_canonical_count(self, db):
        names = db.canonical_names("nfl")
        assert len(names) >= 32  # 32 NFL teams
