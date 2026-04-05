"""
Team alias database.

Maps every known variant of a team name to a canonical name.
This is the core of cross-venue name normalization.

Coverage:
  - Full names (Los Angeles Lakers)
  - City only (Los Angeles, LA)
  - Mascot only (Lakers)
  - Abbreviations (LAL, LAK, LA)
  - Common nicknames

Design: Two-level lookup.
  Level 1: exact string match (fast dict lookup)
  Level 2: fuzzy match via rapidfuzz (fallback, scored)

All canonical names are in Title Case full team names.
"""

from __future__ import annotations

import re
from typing import Optional

try:
    from rapidfuzz import fuzz, process
    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False


# ── NBA Teams ─────────────────────────────────────────────────────────────────
_NBA_ALIASES: dict[str, str] = {
    # Atlanta Hawks
    "atlanta hawks": "Atlanta Hawks", "hawks": "Atlanta Hawks",
    "atl": "Atlanta Hawks", "atlanta": "Atlanta Hawks",

    # Boston Celtics
    "boston celtics": "Boston Celtics", "celtics": "Boston Celtics",
    "bos": "Boston Celtics", "boston": "Boston Celtics",

    # Brooklyn Nets
    "brooklyn nets": "Brooklyn Nets", "nets": "Brooklyn Nets",
    "bkn": "Brooklyn Nets", "brooklyn": "Brooklyn Nets",

    # Charlotte Hornets
    "charlotte hornets": "Charlotte Hornets", "hornets": "Charlotte Hornets",
    "cha": "Charlotte Hornets", "charlotte": "Charlotte Hornets",

    # Chicago Bulls
    "chicago bulls": "Chicago Bulls", "bulls": "Chicago Bulls",
    "chi": "Chicago Bulls", "chicago": "Chicago Bulls",

    # Cleveland Cavaliers
    "cleveland cavaliers": "Cleveland Cavaliers",
    "cavaliers": "Cleveland Cavaliers", "cavs": "Cleveland Cavaliers",
    "cle": "Cleveland Cavaliers", "cleveland": "Cleveland Cavaliers",

    # Dallas Mavericks
    "dallas mavericks": "Dallas Mavericks",
    "mavericks": "Dallas Mavericks", "mavs": "Dallas Mavericks",
    "dal": "Dallas Mavericks", "dallas": "Dallas Mavericks",

    # Denver Nuggets
    "denver nuggets": "Denver Nuggets", "nuggets": "Denver Nuggets",
    "den": "Denver Nuggets", "denver": "Denver Nuggets",

    # Detroit Pistons
    "detroit pistons": "Detroit Pistons", "pistons": "Detroit Pistons",
    "det": "Detroit Pistons", "detroit": "Detroit Pistons",

    # Golden State Warriors
    "golden state warriors": "Golden State Warriors",
    "warriors": "Golden State Warriors",
    "gsw": "Golden State Warriors", "golden state": "Golden State Warriors",
    "gs": "Golden State Warriors",

    # Houston Rockets
    "houston rockets": "Houston Rockets", "rockets": "Houston Rockets",
    "hou": "Houston Rockets", "houston": "Houston Rockets",

    # Indiana Pacers
    "indiana pacers": "Indiana Pacers", "pacers": "Indiana Pacers",
    "ind": "Indiana Pacers", "indiana": "Indiana Pacers",

    # Los Angeles Clippers
    "los angeles clippers": "LA Clippers", "la clippers": "LA Clippers",
    "clippers": "LA Clippers", "lac": "LA Clippers",

    # Los Angeles Lakers
    "los angeles lakers": "LA Lakers", "la lakers": "LA Lakers",
    "lakers": "LA Lakers", "lal": "LA Lakers", "la": "LA Lakers",

    # Memphis Grizzlies
    "memphis grizzlies": "Memphis Grizzlies", "grizzlies": "Memphis Grizzlies",
    "mem": "Memphis Grizzlies", "memphis": "Memphis Grizzlies",

    # Miami Heat
    "miami heat": "Miami Heat", "heat": "Miami Heat",
    "mia": "Miami Heat", "miami": "Miami Heat",

    # Milwaukee Bucks
    "milwaukee bucks": "Milwaukee Bucks", "bucks": "Milwaukee Bucks",
    "mil": "Milwaukee Bucks", "milwaukee": "Milwaukee Bucks",

    # Minnesota Timberwolves
    "minnesota timberwolves": "Minnesota Timberwolves",
    "timberwolves": "Minnesota Timberwolves", "wolves": "Minnesota Timberwolves",
    "min": "Minnesota Timberwolves", "minnesota": "Minnesota Timberwolves",

    # New Orleans Pelicans
    "new orleans pelicans": "New Orleans Pelicans",
    "pelicans": "New Orleans Pelicans",
    "nop": "New Orleans Pelicans", "new orleans": "New Orleans Pelicans",
    "no": "New Orleans Pelicans",

    # New York Knicks
    "new york knicks": "New York Knicks", "knicks": "New York Knicks",
    "nyk": "New York Knicks", "new york": "New York Knicks", "ny": "New York Knicks",

    # Oklahoma City Thunder
    "oklahoma city thunder": "Oklahoma City Thunder",
    "thunder": "Oklahoma City Thunder",
    "okc": "Oklahoma City Thunder", "oklahoma city": "Oklahoma City Thunder",
    "oklahoma": "Oklahoma City Thunder",

    # Orlando Magic
    "orlando magic": "Orlando Magic", "magic": "Orlando Magic",
    "orl": "Orlando Magic", "orlando": "Orlando Magic",

    # Philadelphia 76ers
    "philadelphia 76ers": "Philadelphia 76ers", "76ers": "Philadelphia 76ers",
    "sixers": "Philadelphia 76ers", "phi": "Philadelphia 76ers",
    "philadelphia": "Philadelphia 76ers", "philly": "Philadelphia 76ers",

    # Phoenix Suns
    "phoenix suns": "Phoenix Suns", "suns": "Phoenix Suns",
    "phx": "Phoenix Suns", "phoenix": "Phoenix Suns",

    # Portland Trail Blazers
    "portland trail blazers": "Portland Trail Blazers",
    "trail blazers": "Portland Trail Blazers", "blazers": "Portland Trail Blazers",
    "por": "Portland Trail Blazers", "portland": "Portland Trail Blazers",

    # Sacramento Kings
    "sacramento kings": "Sacramento Kings", "kings": "Sacramento Kings",
    "sac": "Sacramento Kings", "sacramento": "Sacramento Kings",

    # San Antonio Spurs
    "san antonio spurs": "San Antonio Spurs", "spurs": "San Antonio Spurs",
    "sas": "San Antonio Spurs", "san antonio": "San Antonio Spurs",

    # Toronto Raptors
    "toronto raptors": "Toronto Raptors", "raptors": "Toronto Raptors",
    "tor": "Toronto Raptors", "toronto": "Toronto Raptors",

    # Utah Jazz
    "utah jazz": "Utah Jazz", "jazz": "Utah Jazz",
    "uta": "Utah Jazz", "utah": "Utah Jazz",

    # Washington Wizards
    "washington wizards": "Washington Wizards", "wizards": "Washington Wizards",
    "was": "Washington Wizards", "washington": "Washington Wizards",
    "wiz": "Washington Wizards",
}

# ── NFL Teams ─────────────────────────────────────────────────────────────────
_NFL_ALIASES: dict[str, str] = {
    "arizona cardinals": "Arizona Cardinals", "cardinals": "Arizona Cardinals",
    "ari": "Arizona Cardinals", "arizona": "Arizona Cardinals",

    "atlanta falcons": "Atlanta Falcons", "falcons": "Atlanta Falcons",
    "atl": "Atlanta Falcons",

    "baltimore ravens": "Baltimore Ravens", "ravens": "Baltimore Ravens",
    "bal": "Baltimore Ravens", "baltimore": "Baltimore Ravens",

    "buffalo bills": "Buffalo Bills", "bills": "Buffalo Bills",
    "buf": "Buffalo Bills", "buffalo": "Buffalo Bills",

    "carolina panthers": "Carolina Panthers", "panthers": "Carolina Panthers",
    "car": "Carolina Panthers", "carolina": "Carolina Panthers",

    "chicago bears": "Chicago Bears", "bears": "Chicago Bears",
    "chi": "Chicago Bears",

    "cincinnati bengals": "Cincinnati Bengals", "bengals": "Cincinnati Bengals",
    "cin": "Cincinnati Bengals", "cincinnati": "Cincinnati Bengals",

    "cleveland browns": "Cleveland Browns", "browns": "Cleveland Browns",
    "cle": "Cleveland Browns",

    "dallas cowboys": "Dallas Cowboys", "cowboys": "Dallas Cowboys",
    "dal": "Dallas Cowboys",

    "denver broncos": "Denver Broncos", "broncos": "Denver Broncos",
    "den": "Denver Broncos",

    "detroit lions": "Detroit Lions", "lions": "Detroit Lions",
    "det": "Detroit Lions",

    "green bay packers": "Green Bay Packers", "packers": "Green Bay Packers",
    "gb": "Green Bay Packers", "gnb": "Green Bay Packers", "green bay": "Green Bay Packers",

    "houston texans": "Houston Texans", "texans": "Houston Texans",
    "hou": "Houston Texans",

    "indianapolis colts": "Indianapolis Colts", "colts": "Indianapolis Colts",
    "ind": "Indianapolis Colts", "indianapolis": "Indianapolis Colts",

    "jacksonville jaguars": "Jacksonville Jaguars", "jaguars": "Jacksonville Jaguars",
    "jax": "Jacksonville Jaguars", "jacksonville": "Jacksonville Jaguars",

    "kansas city chiefs": "Kansas City Chiefs", "chiefs": "Kansas City Chiefs",
    "kc": "Kansas City Chiefs", "kan": "Kansas City Chiefs",
    "kansas city": "Kansas City Chiefs",

    "las vegas raiders": "Las Vegas Raiders", "raiders": "Las Vegas Raiders",
    "lv": "Las Vegas Raiders", "lvr": "Las Vegas Raiders",
    "las vegas": "Las Vegas Raiders", "oakland raiders": "Las Vegas Raiders",

    "los angeles chargers": "LA Chargers", "chargers": "LA Chargers",
    "lac": "LA Chargers",

    "los angeles rams": "LA Rams", "rams": "LA Rams", "lar": "LA Rams",

    "miami dolphins": "Miami Dolphins", "dolphins": "Miami Dolphins",
    "mia": "Miami Dolphins",

    "minnesota vikings": "Minnesota Vikings", "vikings": "Minnesota Vikings",
    "min": "Minnesota Vikings",

    "new england patriots": "New England Patriots", "patriots": "New England Patriots",
    "pats": "New England Patriots", "ne": "New England Patriots",
    "nwe": "New England Patriots", "new england": "New England Patriots",

    "new orleans saints": "New Orleans Saints", "saints": "New Orleans Saints",
    "no": "New Orleans Saints", "nor": "New Orleans Saints",
    "new orleans": "New Orleans Saints",

    "new york giants": "New York Giants", "giants": "New York Giants",
    "nyg": "New York Giants",

    "new york jets": "New York Jets", "jets": "New York Jets",
    "nyj": "New York Jets",

    "philadelphia eagles": "Philadelphia Eagles", "eagles": "Philadelphia Eagles",
    "phi": "Philadelphia Eagles",

    "pittsburgh steelers": "Pittsburgh Steelers", "steelers": "Pittsburgh Steelers",
    "pit": "Pittsburgh Steelers", "pittsburgh": "Pittsburgh Steelers",

    "san francisco 49ers": "San Francisco 49ers", "49ers": "San Francisco 49ers",
    "niners": "San Francisco 49ers", "sf": "San Francisco 49ers",
    "sfo": "San Francisco 49ers", "san francisco": "San Francisco 49ers",

    "seattle seahawks": "Seattle Seahawks", "seahawks": "Seattle Seahawks",
    "sea": "Seattle Seahawks", "seattle": "Seattle Seahawks",

    "tampa bay buccaneers": "Tampa Bay Buccaneers",
    "buccaneers": "Tampa Bay Buccaneers", "bucs": "Tampa Bay Buccaneers",
    "tb": "Tampa Bay Buccaneers", "tam": "Tampa Bay Buccaneers",
    "tampa bay": "Tampa Bay Buccaneers",

    "tennessee titans": "Tennessee Titans", "titans": "Tennessee Titans",
    "ten": "Tennessee Titans", "tennessee": "Tennessee Titans",

    "washington commanders": "Washington Commanders",
    "commanders": "Washington Commanders",
    "was": "Washington Commanders", "wsh": "Washington Commanders",
    "washington football team": "Washington Commanders",
    "washington redskins": "Washington Commanders",
}

# ── MLB Teams ─────────────────────────────────────────────────────────────────
_MLB_ALIASES: dict[str, str] = {
    "arizona diamondbacks": "Arizona Diamondbacks",
    "diamondbacks": "Arizona Diamondbacks", "dbacks": "Arizona Diamondbacks",
    "ari": "Arizona Diamondbacks",

    "atlanta braves": "Atlanta Braves", "braves": "Atlanta Braves",
    "atl": "Atlanta Braves",

    "baltimore orioles": "Baltimore Orioles", "orioles": "Baltimore Orioles",
    "bal": "Baltimore Orioles",

    "boston red sox": "Boston Red Sox", "red sox": "Boston Red Sox",
    "bos": "Boston Red Sox", "redsox": "Boston Red Sox",

    "chicago cubs": "Chicago Cubs", "cubs": "Chicago Cubs", "chc": "Chicago Cubs",

    "chicago white sox": "Chicago White Sox", "white sox": "Chicago White Sox",
    "chw": "Chicago White Sox", "cws": "Chicago White Sox",

    "cincinnati reds": "Cincinnati Reds", "reds": "Cincinnati Reds",
    "cin": "Cincinnati Reds",

    "cleveland guardians": "Cleveland Guardians",
    "guardians": "Cleveland Guardians", "cle": "Cleveland Guardians",
    "cleveland indians": "Cleveland Guardians",

    "colorado rockies": "Colorado Rockies", "rockies": "Colorado Rockies",
    "col": "Colorado Rockies",

    "detroit tigers": "Detroit Tigers", "tigers": "Detroit Tigers",
    "det": "Detroit Tigers",

    "houston astros": "Houston Astros", "astros": "Houston Astros",
    "hou": "Houston Astros",

    "kansas city royals": "Kansas City Royals", "royals": "Kansas City Royals",
    "kc": "Kansas City Royals",

    "los angeles angels": "LA Angels", "angels": "LA Angels",
    "laa": "LA Angels", "anaheim angels": "LA Angels",

    "los angeles dodgers": "LA Dodgers", "dodgers": "LA Dodgers",
    "lad": "LA Dodgers",

    "miami marlins": "Miami Marlins", "marlins": "Miami Marlins",
    "mia": "Miami Marlins",

    "milwaukee brewers": "Milwaukee Brewers", "brewers": "Milwaukee Brewers",
    "mil": "Milwaukee Brewers",

    "minnesota twins": "Minnesota Twins", "twins": "Minnesota Twins",
    "min": "Minnesota Twins",

    "new york mets": "New York Mets", "mets": "New York Mets",
    "nym": "New York Mets",

    "new york yankees": "New York Yankees", "yankees": "New York Yankees",
    "nyy": "New York Yankees",

    "oakland athletics": "Oakland Athletics", "athletics": "Oakland Athletics",
    "a's": "Oakland Athletics", "oak": "Oakland Athletics",

    "philadelphia phillies": "Philadelphia Phillies",
    "phillies": "Philadelphia Phillies", "phi": "Philadelphia Phillies",

    "pittsburgh pirates": "Pittsburgh Pirates", "pirates": "Pittsburgh Pirates",
    "pit": "Pittsburgh Pirates",

    "san diego padres": "San Diego Padres", "padres": "San Diego Padres",
    "sd": "San Diego Padres", "sdp": "San Diego Padres",

    "san francisco giants": "San Francisco Giants",
    "sf giants": "San Francisco Giants", "sfg": "San Francisco Giants",
    "sf": "San Francisco Giants",

    "seattle mariners": "Seattle Mariners", "mariners": "Seattle Mariners",
    "sea": "Seattle Mariners",

    "st. louis cardinals": "St. Louis Cardinals",
    "st louis cardinals": "St. Louis Cardinals",
    "cardinals": "St. Louis Cardinals", "stl": "St. Louis Cardinals",

    "tampa bay rays": "Tampa Bay Rays", "rays": "Tampa Bay Rays",
    "tb": "Tampa Bay Rays", "tbr": "Tampa Bay Rays",

    "texas rangers": "Texas Rangers", "rangers": "Texas Rangers",
    "tex": "Texas Rangers",

    "toronto blue jays": "Toronto Blue Jays", "blue jays": "Toronto Blue Jays",
    "tor": "Toronto Blue Jays", "tbj": "Toronto Blue Jays",

    "washington nationals": "Washington Nationals",
    "nationals": "Washington Nationals", "nats": "Washington Nationals",
    "was": "Washington Nationals", "wsn": "Washington Nationals",
}

# ── NHL Teams ─────────────────────────────────────────────────────────────────
_NHL_ALIASES: dict[str, str] = {
    "anaheim ducks": "Anaheim Ducks", "ducks": "Anaheim Ducks",
    "ana": "Anaheim Ducks",

    "arizona coyotes": "Arizona Coyotes", "coyotes": "Arizona Coyotes",
    "ari": "Arizona Coyotes",

    "boston bruins": "Boston Bruins", "bruins": "Boston Bruins",
    "bos": "Boston Bruins",

    "buffalo sabres": "Buffalo Sabres", "sabres": "Buffalo Sabres",
    "buf": "Buffalo Sabres",

    "calgary flames": "Calgary Flames", "flames": "Calgary Flames",
    "cgy": "Calgary Flames",

    "carolina hurricanes": "Carolina Hurricanes",
    "hurricanes": "Carolina Hurricanes", "car": "Carolina Hurricanes",
    "canes": "Carolina Hurricanes",

    "chicago blackhawks": "Chicago Blackhawks",
    "blackhawks": "Chicago Blackhawks", "chi": "Chicago Blackhawks",
    "hawks": "Chicago Blackhawks",

    "colorado avalanche": "Colorado Avalanche",
    "avalanche": "Colorado Avalanche", "col": "Colorado Avalanche",
    "avs": "Colorado Avalanche",

    "columbus blue jackets": "Columbus Blue Jackets",
    "blue jackets": "Columbus Blue Jackets", "cbj": "Columbus Blue Jackets",

    "dallas stars": "Dallas Stars", "stars": "Dallas Stars",
    "dal": "Dallas Stars",

    "detroit red wings": "Detroit Red Wings",
    "red wings": "Detroit Red Wings", "det": "Detroit Red Wings",

    "edmonton oilers": "Edmonton Oilers", "oilers": "Edmonton Oilers",
    "edm": "Edmonton Oilers",

    "florida panthers": "Florida Panthers",
    "fla": "Florida Panthers",

    "los angeles kings": "LA Kings", "kings": "LA Kings",
    "lak": "LA Kings", "la kings": "LA Kings",

    "minnesota wild": "Minnesota Wild", "wild": "Minnesota Wild",
    "min": "Minnesota Wild",

    "montreal canadiens": "Montreal Canadiens",
    "canadiens": "Montreal Canadiens", "habs": "Montreal Canadiens",
    "mtl": "Montreal Canadiens",

    "nashville predators": "Nashville Predators",
    "predators": "Nashville Predators", "preds": "Nashville Predators",
    "nsh": "Nashville Predators",

    "new jersey devils": "New Jersey Devils", "devils": "New Jersey Devils",
    "njd": "New Jersey Devils", "nj": "New Jersey Devils",

    "new york islanders": "New York Islanders",
    "islanders": "New York Islanders", "nyi": "New York Islanders",

    "new york rangers": "New York Rangers",
    "nyr": "New York Rangers",

    "ottawa senators": "Ottawa Senators", "senators": "Ottawa Senators",
    "ott": "Ottawa Senators", "sens": "Ottawa Senators",

    "philadelphia flyers": "Philadelphia Flyers",
    "flyers": "Philadelphia Flyers", "phi": "Philadelphia Flyers",

    "pittsburgh penguins": "Pittsburgh Penguins",
    "penguins": "Pittsburgh Penguins", "pens": "Pittsburgh Penguins",
    "pit": "Pittsburgh Penguins",

    "san jose sharks": "San Jose Sharks", "sharks": "San Jose Sharks",
    "sjs": "San Jose Sharks",

    "seattle kraken": "Seattle Kraken", "kraken": "Seattle Kraken",
    "sea": "Seattle Kraken",

    "st. louis blues": "St. Louis Blues", "blues": "St. Louis Blues",
    "stl": "St. Louis Blues",

    "tampa bay lightning": "Tampa Bay Lightning",
    "lightning": "Tampa Bay Lightning", "tbl": "Tampa Bay Lightning",
    "bolts": "Tampa Bay Lightning",

    "toronto maple leafs": "Toronto Maple Leafs",
    "maple leafs": "Toronto Maple Leafs", "leafs": "Toronto Maple Leafs",
    "tor": "Toronto Maple Leafs",

    "utah hockey club": "Utah Hockey Club", "utah hc": "Utah Hockey Club",

    "vancouver canucks": "Vancouver Canucks", "canucks": "Vancouver Canucks",
    "van": "Vancouver Canucks",

    "vegas golden knights": "Vegas Golden Knights",
    "golden knights": "Vegas Golden Knights", "vgk": "Vegas Golden Knights",
    "vegas": "Vegas Golden Knights",

    "washington capitals": "Washington Capitals",
    "capitals": "Washington Capitals", "caps": "Washington Capitals",
    "was": "Washington Capitals", "wsh": "Washington Capitals",

    "winnipeg jets": "Winnipeg Jets", "jets": "Winnipeg Jets",
    "wpg": "Winnipeg Jets",
}

# Per-sport alias maps
_SPORT_ALIAS_MAPS: dict[str, dict[str, str]] = {
    "nba": _NBA_ALIASES,
    "nfl": _NFL_ALIASES,
    "mlb": _MLB_ALIASES,
    "nhl": _NHL_ALIASES,
}

# Cross-sport map (used when sport is not specified)
_ALL_ALIASES: dict[str, str] = {
    **_NBA_ALIASES,
    **_NFL_ALIASES,
    **_MLB_ALIASES,
    **_NHL_ALIASES,
}


class TeamAliasDB:
    """
    Multi-sport team alias resolution database.

    Lookup priority:
      1. Sport-specific exact match (fastest, O(1))
      2. Cross-sport exact match
      3. Fuzzy match within sport (fallback; scored)
    """

    def __init__(self) -> None:
        self._sport_maps = _SPORT_ALIAS_MAPS
        self._all_map = _ALL_ALIASES

    def resolve(self, name: str, sport: Optional[str] = None) -> str:
        """
        Resolve a team name variant to its canonical form.
        Returns the canonical name, or the original if unrecognized.
        """
        normalized = self._normalize_key(name)
        if not normalized:
            return name

        # Sport-specific lookup
        if sport and sport in self._sport_maps:
            result = self._sport_maps[sport].get(normalized)
            if result:
                return result

        # Cross-sport lookup
        result = self._all_map.get(normalized)
        if result:
            return result

        # Fuzzy match fallback
        if HAS_RAPIDFUZZ and len(normalized) >= 3:
            candidates = (
                list(self._sport_maps[sport].keys())
                if sport and sport in self._sport_maps
                else list(self._all_map.keys())
            )
            match = process.extractOne(
                normalized,
                candidates,
                scorer=fuzz.ratio,
                score_cutoff=80,
            )
            if match:
                matched_key = match[0]
                source = (
                    self._sport_maps[sport]
                    if sport and sport in self._sport_maps
                    else self._all_map
                )
                return source.get(matched_key, name)

        # Return title-cased original as fallback
        return name.title()

    def canonical_names(self, sport: str) -> list[str]:
        """Return all canonical names for a sport."""
        if sport not in self._sport_maps:
            return []
        return sorted(set(self._sport_maps[sport].values()))

    def fuzzy_match_score(
        self,
        name_a: str,
        name_b: str,
        sport: Optional[str] = None,
    ) -> float:
        """
        Return similarity score [0, 1] between two team name variants.
        Resolves both to canonical first, then compares.
        """
        canon_a = self.resolve(name_a, sport)
        canon_b = self.resolve(name_b, sport)

        if canon_a == canon_b:
            return 1.0

        if not HAS_RAPIDFUZZ:
            return float(canon_a.lower() == canon_b.lower())

        return fuzz.ratio(canon_a.lower(), canon_b.lower()) / 100.0

    @staticmethod
    def _normalize_key(name: str) -> str:
        """Normalize input to lowercase, strip punctuation for dict lookup."""
        # Remove common articles and punctuation
        cleaned = re.sub(r"[^a-z0-9\s]", "", name.lower().strip())
        # Collapse whitespace
        return " ".join(cleaned.split())
