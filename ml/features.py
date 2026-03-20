from __future__ import annotations
import datetime as dt
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import or_
from db import SessionLocal
from models import Match


@dataclass
class TeamStats:
    games: int
    wins: int

    @property
    def winrate(self) -> float:
        return self.wins / self.games if self.games > 0 else 0.5


def _team_stats_before(session, team: str, before_time: Optional[dt.datetime]) -> TeamStats:
    q = session.query(Match).filter(Match.status == "finished").filter(
        or_(Match.team_a == team, Match.team_b == team)
    )
    if before_time is not None:
        q = q.filter(Match.start_time < before_time)

    games = q.count()

    wins = 0
    # winner 是 "A"/"B"，但 A/B 是相对每一场的 team_a/team_b
    rows = q.with_entities(Match.team_a, Match.team_b, Match.winner).all()
    for a, b, w in rows:
        if not w:
            continue
        if w == "A" and a == team:
            wins += 1
        elif w == "B" and b == team:
            wins += 1

    return TeamStats(games=games, wins=wins)


def _h2h_before(session, team_a: str, team_b: str, before_time: Optional[dt.datetime]) -> tuple[int, int]:
    """
    returns (h2h_cnt, h2h_a_wins)
    """
    q = session.query(Match).filter(Match.status == "finished").filter(
        or_(
            (Match.team_a == team_a) & (Match.team_b == team_b),
            (Match.team_a == team_b) & (Match.team_b == team_a),
        )
    )
    if before_time is not None:
        q = q.filter(Match.start_time < before_time)

    rows = q.with_entities(Match.team_a, Match.team_b, Match.winner).all()
    h2h_cnt = 0
    h2h_a_wins = 0
    for a, b, w in rows:
        if not w:
            continue
        h2h_cnt += 1
        # 判断这场里 “team_a（我们输入的）” 是否获胜
        if w == "A" and a == team_a:
            h2h_a_wins += 1
        elif w == "B" and b == team_a:
            h2h_a_wins += 1

    return h2h_cnt, h2h_a_wins


def build_features_for_match(match_id: int) -> dict:
    """
    给单场比赛生成特征（用于在线预测）
    """
    session = SessionLocal()
    try:
        m = session.query(Match).filter(Match.id == match_id).first()
        if not m or not m.team_a or not m.team_b:
            return {}

        before_time = m.start_time  # 用比赛开始时间作为切分点
        a = m.team_a
        b = m.team_b

        a_stats = _team_stats_before(session, a, before_time)
        b_stats = _team_stats_before(session, b, before_time)

        h2h_cnt, h2h_a_wins = _h2h_before(session, a, b, before_time)

        x = {
            "winrate_a": a_stats.winrate,
            "winrate_b": b_stats.winrate,
            "games_a": a_stats.games,
            "games_b": b_stats.games,
            "h2h_cnt": h2h_cnt,
            "h2h_winrate_a": (h2h_a_wins / h2h_cnt) if h2h_cnt > 0 else 0.5,
        }
        return x
    finally:
        session.close()
