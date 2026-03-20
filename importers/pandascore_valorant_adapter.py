import json
import datetime as dt
import requests


class PandaScoreValorantAdapter:
    """
    Data source: https://developers.pandascore.co
    Endpoint: /valorant/matches
    """

    BASE_URL = "https://api.pandascore.co/valorant/matches"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def fetch_matches(self, days: int = 7, past_days: int = 180, status: str | None = None) -> list[dict]:
        """
        Fetch matches in time window:
            [now - past_days, now + days]

        If status is provided (e.g. "finished"), only return that status.
        Uses pagination, up to 20 pages (2000 matches max).
        """
        now = dt.datetime.utcnow()
        start = (now - dt.timedelta(days=past_days)).date().isoformat()
        end = (now + dt.timedelta(days=days)).date().isoformat()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }

        params = {
            "sort": "-begin_at",
            "page[size]": 100,
            "range[begin_at]": f"{start},{end}",
        }

        # PandaScore supports filter[status]=finished/running/not_started...
        if status:
            params["filter[status]"] = status

        all_items: list[dict] = []
        page = 1

        while True:
            params["page[number]"] = page

            resp = requests.get(
                self.BASE_URL,
                headers=headers,
                params=params,
                timeout=20,
            )
            resp.raise_for_status()

            items = resp.json()
            if not items:
                break

            all_items.extend(items)

            # If current page is not full, no more pages.
            if len(items) < params["page[size]"]:
                break

            page += 1
            if page > 20:
                break

        return all_items

    def normalize_match(self, raw: dict) -> dict:
        """
        Normalize PandaScore match JSON -> your Match ORM fields
        Note:
          - raw_json MUST be string for SQLite Text column.
          - start_time is datetime (timezone-aware if begin_at has Z).
        """
        # Parse begin_at
        start_time = None
        begin_at = raw.get("begin_at")  # e.g. "2026-02-26T23:00:00Z"
        if begin_at:
            try:
                start_time = dt.datetime.fromisoformat(begin_at.replace("Z", "+00:00"))
            except Exception:
                start_time = None

        # Teams
        opponents = raw.get("opponents") or []
        team_a = None
        team_b = None
        if len(opponents) > 0 and opponents[0].get("opponent"):
            team_a = opponents[0]["opponent"].get("name")
        if len(opponents) > 1 and opponents[1].get("opponent"):
            team_b = opponents[1]["opponent"].get("name")

        # Scores
        score_a = None
        score_b = None
        results = raw.get("results") or []
        if len(results) >= 2:
            score_a = results[0].get("score")
            score_b = results[1].get("score")

        # Winner (A/B)
        winner = None
        winner_id = raw.get("winner_id")
        if winner_id and len(opponents) >= 2:
            a_id = opponents[0]["opponent"].get("id") if opponents[0].get("opponent") else None
            b_id = opponents[1]["opponent"].get("id") if opponents[1].get("opponent") else None
            if a_id and winner_id == a_id:
                winner = "A"
            elif b_id and winner_id == b_id:
                winner = "B"

        # League / Tournament name
        league_name = None
        tournament_name = None
        if isinstance(raw.get("league"), dict):
            league_name = raw["league"].get("name")
        if isinstance(raw.get("tournament"), dict):
            tournament_name = raw["tournament"].get("name")

        league_field = league_name
        if tournament_name:
            league_field = f"{league_name} / {tournament_name}" if league_name else tournament_name

        # BO
        bo = raw.get("number_of_games")

        return {
            "source": "pandascore",
            "source_match_id": str(raw.get("id")),
            "start_time": start_time,
            "league": league_field,
            "team_a": team_a,
            "team_b": team_b,
            "score_a": score_a,
            "score_b": score_b,
            "winner": winner,
            "status": raw.get("status"),
            "bo": bo,
            # ✅ IMPORTANT: store as TEXT (JSON string) for SQLite
            "raw_json": json.dumps(raw, ensure_ascii=False),
        }
