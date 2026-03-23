from flask import Flask, jsonify, request, render_template, session, redirect, url_for
from sqlalchemy import or_
import json
import os
import joblib
import numpy as np
import torch
import torch.nn as nn
import requests
from datetime import datetime, timezone, timedelta

CHINA_TZ = timezone(timedelta(hours=8))

from models import Match, User, MatchReminder

from apscheduler.schedulers.background import BackgroundScheduler
from werkzeug.security import generate_password_hash, check_password_hash

from db import Base, engine, SessionLocal
from models import (
    Match, User, Post, Comment, Like,
    MatchComment, MatchReminder, MatchFavorite,
    Team, Player
)
from importers.pandascore_valorant_adapter import PandaScoreValorantAdapter
from config_local import PANDASCORE_API_TOKEN
from ml.features import build_features_for_match
from category_config import classify_league

app = Flask(__name__)
app.secret_key = "dev-secret-key"
Base.metadata.create_all(bind=engine)

MLP_MODEL_PATH = os.path.join("ml", "mlp_model.pth")
MLP_SCALER_PATH = os.path.join("ml", "mlp_scaler.pkl")
VLR_API_BASE = "http://127.0.0.1:8000/api/v1"

class MLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def _load_mlp_bundle():
    if not os.path.exists(MLP_MODEL_PATH):
        raise FileNotFoundError(
            f"MLP model file not found: {MLP_MODEL_PATH}. Please run: python -m ml.train_mlp"
        )

    if not os.path.exists(MLP_SCALER_PATH):
        raise FileNotFoundError(
            f"MLP scaler file not found: {MLP_SCALER_PATH}. Please run: python -m ml.train_mlp"
        )

    bundle = joblib.load(MLP_SCALER_PATH)
    if not isinstance(bundle, dict) or "scaler" not in bundle or "features" not in bundle:
        raise RuntimeError("Invalid scaler bundle format. Expect dict with keys: scaler, features")

    scaler = bundle["scaler"]
    feature_names = bundle["features"]

    model = MLP(input_dim=len(feature_names))
    model.load_state_dict(torch.load(MLP_MODEL_PATH, map_location="cpu"))
    model.eval()

    return model, scaler, feature_names

# =========================
# VLR 接口辅助函数
# =========================

def _vlr_get(path: str, params: dict | None = None):
    url = f"{VLR_API_BASE}{path}"
    res = requests.get(url, params=params, timeout=15)
    res.raise_for_status()
    return res.json()

def vlr_search(search_category: str, search_term: str):
    return _vlr_get("/search", {
        "search_category": search_category,
        "search_term": search_term
    })

def vlr_get_team(team_id: str):
    return _vlr_get(f"/team/{team_id}")

def vlr_get_player(player_id: str):
    return _vlr_get(f"/player/{player_id}")

def _extract_first(data: dict, keys: list[str], default=None):
    if not isinstance(data, dict):
        return default
    for key in keys:
        value = data.get(key)
        if value not in [None, ""]:
            return value
    return default

def _normalize_search_results(results):
    if isinstance(results, list):
        return results

    if isinstance(results, dict):
        for key in ["data", "items", "results", "teams", "players"]:
            value = results.get(key)
            if isinstance(value, list):
                return value

    return []

def _parse_team_payload(payload: dict):
    data = payload

    if isinstance(payload, dict):
        if isinstance(payload.get("data"), dict):
            data = payload["data"]
        if isinstance(data.get("team"), dict):
            data = data["team"]

    team_id = _extract_first(data, ["id", "team_id"])
    name = _extract_first(data, ["name", "team_name"], "Unknown Team")
    slug = _extract_first(data, ["slug", "url", "link"])
    acronym = _extract_first(data, ["code", "acronym", "short_name", "abbr"])
    region = _extract_first(data, ["region", "country", "location"])
    logo_url = _extract_first(data, ["logo", "logo_url", "image", "image_url", "img"])

    players = (
        data.get("players")
        or data.get("roster")
        or data.get("members")
        or data.get("lineup")
        or []
    )

    return {
        "source_team_id": str(team_id) if team_id is not None else "",
        "name": name,
        "slug": slug,
        "acronym": acronym,
        "region": region,
        "logo_url": logo_url,
        "players": players if isinstance(players, list) else [],
        "raw": data
    }

def _parse_player_payload(payload: dict):
    data = payload

    if isinstance(payload, dict):
        if isinstance(payload.get("data"), dict):
            data = payload["data"]
        if isinstance(data.get("player"), dict):
            data = data["player"]

    player_id = _extract_first(data, ["id", "player_id"])

    # 优先取游戏ID/昵称
    nickname = _extract_first(
        data,
        ["handle", "nickName", "nickname", "ign", "screen_name", "alias"],
        None
    )

    # 真实姓名
    real_name = _extract_first(
        data,
        ["realName", "real_name", "full_name", "name"],
        None
    )

    # 兜底
    if not nickname:
        nickname = _extract_first(data, ["name"], "Unknown Player")

    nationality = _extract_first(data, ["country", "nationality"])
    role = _extract_first(data, ["role", "position"])
    image_url = _extract_first(data, ["image", "image_url", "photo", "avatar", "img"])

    team_data = data.get("team") or {}
    team_ref = None
    if isinstance(team_data, dict) and team_data:
        team_ref = {
            "source_team_id": str(_extract_first(team_data, ["id", "team_id"], "")),
            "name": _extract_first(team_data, ["name", "team_name"]),
            "slug": _extract_first(team_data, ["slug", "url", "link"]),
            "acronym": _extract_first(team_data, ["code", "acronym", "short_name", "abbr"]),
            "region": _extract_first(team_data, ["region", "country", "location"]),
            "logo_url": _extract_first(team_data, ["logo", "logo_url", "image", "image_url", "img"]),
            "raw": team_data
        }

    return {
        "source_player_id": str(player_id) if player_id is not None else "",
        "nickname": nickname,
        "real_name": real_name,
        "nationality": nationality,
        "role": role,
        "image_url": image_url,
        "team": team_ref,
        "raw": data
    }

def upsert_team_from_vlr_payload(payload: dict):
    parsed = _parse_team_payload(payload)
    source_team_id = parsed["source_team_id"]
    if not source_team_id:
        return None

    session_db = SessionLocal()
    try:
        team = session_db.query(Team).filter(Team.source_team_id == source_team_id).first()
        if not team:
            team = Team(source_team_id=source_team_id)
            session_db.add(team)

        team.name = parsed["name"]
        team.slug = parsed["slug"]
        team.acronym = parsed["acronym"]
        team.region = parsed["region"]
        team.logo_url = parsed["logo_url"]
        team.raw_json = json.dumps(parsed["raw"], ensure_ascii=False)

        session_db.commit()
        session_db.refresh(team)
        return team
    except Exception:
        session_db.rollback()
        raise
    finally:
        session_db.close()

def upsert_player_from_vlr_payload(payload: dict):
    parsed = _parse_player_payload(payload)
    source_player_id = parsed["source_player_id"]
    if not source_player_id:
        return None

    session_db = SessionLocal()
    try:
        team_id_local = None
        team_ref = parsed["team"]

        if team_ref and team_ref.get("source_team_id"):
            team = session_db.query(Team).filter(
                Team.source_team_id == team_ref["source_team_id"]
            ).first()

            if not team:
                team = Team(
                    source_team_id=team_ref["source_team_id"],
                    name=team_ref.get("name") or "Unknown Team",
                    slug=team_ref.get("slug"),
                    acronym=team_ref.get("acronym"),
                    region=team_ref.get("region"),
                    logo_url=team_ref.get("logo_url"),
                    raw_json=json.dumps(team_ref.get("raw", {}), ensure_ascii=False)
                )
                session_db.add(team)
                session_db.flush()

            team_id_local = team.id

        player = session_db.query(Player).filter(
            Player.source_player_id == source_player_id
        ).first()

        if not player:
            player = Player(source_player_id=source_player_id)
            session_db.add(player)

        player.nickname = parsed["nickname"]
        player.real_name = parsed["real_name"]
        player.nationality = parsed["nationality"]
        player.role = parsed["role"]
        player.image_url = parsed["image_url"]
        player.team_id = team_id_local
        player.raw_json = json.dumps(parsed["raw"], ensure_ascii=False)

        session_db.commit()
        session_db.refresh(player)
        return player
    except Exception:
        session_db.rollback()
        raise
    finally:
        session_db.close()

def import_single_team_by_source_id(team_source_id: str):
    payload = vlr_get_team(team_source_id)
    parsed = _parse_team_payload(payload)

    if not parsed["source_team_id"]:
        parsed["source_team_id"] = str(team_source_id)

    session_db = SessionLocal()
    try:
        team = session_db.query(Team).filter(
            Team.source_team_id == parsed["source_team_id"]
        ).first()

        if not team:
            team = Team(source_team_id=parsed["source_team_id"])
            session_db.add(team)

        team.name = parsed["name"]
        team.slug = parsed["slug"]
        team.acronym = parsed["acronym"]
        team.region = parsed["region"]
        team.logo_url = parsed["logo_url"]
        team.raw_json = json.dumps(parsed["raw"], ensure_ascii=False)

        session_db.commit()
        session_db.refresh(team)
        return team, parsed
    except Exception:
        session_db.rollback()
        raise
    finally:
        session_db.close()

def import_single_player_by_source_id(player_source_id: str):
    payload = vlr_get_player(player_source_id)
    player = upsert_player_from_vlr_payload(payload)
    return player

def import_player_by_name_and_bind_team(player_name: str, team_obj: Team | None = None):
    if not player_name:
        return None

    results = _normalize_search_results(vlr_search("players", player_name))
    if not results:
        return None

    best = None
    for item in results:
        name = str(item.get("name") or "").strip().lower()
        if name == player_name.strip().lower():
            best = item
            break

    if not best:
        best = results[0]

    player_source_id = str(best.get("id") or "").strip()
    if not player_source_id:
        return None

    payload = vlr_get_player(player_source_id)
    parsed = _parse_player_payload(payload)

    if not parsed["source_player_id"]:
        parsed["source_player_id"] = player_source_id

    session_db = SessionLocal()
    try:
        player = session_db.query(Player).filter(
            Player.source_player_id == parsed["source_player_id"]
        ).first()

        if not player:
            player = Player(source_player_id=parsed["source_player_id"])
            session_db.add(player)

        player.nickname = parsed["nickname"]
        player.real_name = parsed["real_name"]
        player.nationality = parsed["nationality"]
        player.role = parsed["role"]
        player.image_url = parsed["image_url"]
        player.raw_json = json.dumps(parsed["raw"], ensure_ascii=False)

        if team_obj:
            player.team_id = team_obj.id

        session_db.commit()
        session_db.refresh(player)
        return player
    except Exception:
        session_db.rollback()
        raise
    finally:
        session_db.close()

def import_players_for_team_obj(team: Team):
    if not team or not team.source_team_id:
        return 0

    payload = vlr_get_team(team.source_team_id)
    parsed = _parse_team_payload(payload)

    imported_players = 0
    seen_player_source_ids = set()

    for p in parsed.get("players", []) or []:
        try:
            p_id = _extract_first(p, ["id", "player_id"])
            if p_id:
                player = import_single_player_by_source_id(str(p_id))
                if player and player.source_player_id not in seen_player_source_ids:
                    session_db = SessionLocal()
                    try:
                        db_player = session_db.query(Player).filter(
                            Player.id == player.id
                        ).first()
                        if db_player:
                            db_player.team_id = team.id
                            session_db.commit()
                    finally:
                        session_db.close()

                    seen_player_source_ids.add(player.source_player_id)
                    imported_players += 1
                    continue

            player_name = _extract_first(p, ["name", "nickname", "nickName", "handle"])
            if player_name:
                player = import_player_by_name_and_bind_team(player_name, team)
                if player and player.source_player_id not in seen_player_source_ids:
                    seen_player_source_ids.add(player.source_player_id)
                    imported_players += 1

        except Exception:
            continue

    return imported_players

# =========================
# 数据同步辅助函数
# =========================

def upsert_matches(raw_list):
    """
    将抓取到的比赛数据插入/更新到数据库
    返回: inserted, updated
    """
    adapter = PandaScoreValorantAdapter(api_key=PANDASCORE_API_TOKEN)
    session_db = SessionLocal()
    inserted, updated = 0, 0

    try:
        for raw in raw_list:
            sid = str(raw.get("id") or "")
            if not sid:
                continue

            exists = session_db.query(Match).filter(Match.source_match_id == sid).first()
            norm = adapter.normalize_match(raw)

            # SQLite/Text 兜底
            if isinstance(norm.get("raw_json"), (dict, list)):
                norm["raw_json"] = json.dumps(norm["raw_json"], ensure_ascii=False)

            if exists:
                # 已存在则更新
                exists.start_time = norm["start_time"]
                exists.league = norm["league"]
                exists.team_a = norm["team_a"]
                exists.team_b = norm["team_b"]
                exists.score_a = norm["score_a"]
                exists.score_b = norm["score_b"]
                exists.winner = norm["winner"]
                exists.status = norm["status"]
                exists.bo = norm["bo"]
                exists.raw_json = norm["raw_json"]
                updated += 1
            else:
                session_db.add(Match(**norm))
                inserted += 1

        session_db.commit()
        return inserted, updated

    except Exception:
        session_db.rollback()
        raise
    finally:
        session_db.close()


def auto_update_upcoming():
    """
    自动更新未来比赛
    """
    try:
        adapter = PandaScoreValorantAdapter(api_key=PANDASCORE_API_TOKEN)
        raw_list = adapter.fetch_matches(days=30, past_days=0)
        inserted, updated = upsert_matches(raw_list)
        print(f"[scheduler] upcoming done -> fetched={len(raw_list)}, inserted={inserted}, updated={updated}")
    except Exception as e:
        print(f"[scheduler] upcoming error: {e}")


def auto_update_finished():
    """
    自动更新已结束比赛
    这里把 past_days 设大一点，避免老比赛状态长期停留在 not_started
    """
    try:
        adapter = PandaScoreValorantAdapter(api_key=PANDASCORE_API_TOKEN)
        raw_list = adapter.fetch_matches(days=0, past_days=365, status="finished")
        inserted, updated = upsert_matches(raw_list)
        print(f"[scheduler] finished done -> fetched={len(raw_list)}, inserted={inserted}, updated={updated}")
    except Exception as e:
        print(f"[scheduler] finished error: {e}")


def check_match_reminders():
    """
    检查比赛提醒：比赛开始前 15 分钟提醒
    """
    from datetime import datetime, timedelta

    session_db = SessionLocal()
    try:
        now = datetime.utcnow()
        reminder_window_start = now
        reminder_window_end = now + timedelta(minutes=15)

        reminders = (
            session_db.query(MatchReminder, Match)
            .join(Match, Match.id == MatchReminder.match_id)
            .filter(
                MatchReminder.reminded == 0,
                Match.start_time.isnot(None),
                Match.status != "finished"
            )
            .all()
        )

        reminded_count = 0

        for reminder, match in reminders:
            try:
                # start_time 可能是 datetime，也可能是字符串，兼容处理
                match_time = match.start_time

                if isinstance(match_time, str):
                    match_time = datetime.fromisoformat(
                        match_time.replace("Z", "+00:00").replace("+00:00", "")
                    )

                if reminder_window_start <= match_time <= reminder_window_end:
                    user = session_db.query(User).filter(User.id == reminder.user_id).first()
                    if user:
                        print(
                            f"[Reminder] 用户 {user.username} 预约的比赛即将开始: "
                            f"{match.team_a} vs {match.team_b} at {match.start_time}"
                        )

                    reminder.reminded = 1
                    reminded_count += 1

            except Exception as e:
                print(f"[Reminder] 处理提醒失败: {e}")
                continue

        if reminded_count > 0:
            session_db.commit()
            print(f"[Reminder] 已发送 {reminded_count} 条比赛提醒")

    except Exception as e:
        print(f"[Reminder] 检查提醒时出错: {e}")
    finally:
        session_db.close()


def start_scheduler():
    scheduler = BackgroundScheduler()

    # 未来比赛更新
    scheduler.add_job(
        auto_update_upcoming,
        "interval",
        minutes=10,
        id="upcoming_job",
        replace_existing=True
    )

    # 已结束比赛更新
    scheduler.add_job(
        auto_update_finished,
        "interval",
        minutes=5,
        id="finished_job",
        replace_existing=True
    )

    # 比赛提醒检查
    scheduler.add_job(
        check_match_reminders,
        "interval",
        minutes=1,
        id="reminder_job",
        replace_existing=True
    )

    scheduler.start()
    return scheduler

from datetime import datetime, timezone, timedelta

CHINA_TZ = timezone(timedelta(hours=8))

def get_display_status(match_obj):
    """
    页面显示状态修正：
    - finished -> finished
    - not_started 且时间未到 -> not_started
    - not_started 且时间已到但未超过6小时 -> running
    - not_started 且时间已过6小时以上 -> stale_not_started
    - 其他状态原样返回
    """
    status = (match_obj.status or "").lower()
    st = match_obj.start_time

    if not st:
        return status

    try:
        if isinstance(st, str):
            st = datetime.fromisoformat(st.replace("Z", "+00:00"))
        st = st.astimezone(CHINA_TZ)
    except Exception:
        return status

    now = datetime.now(CHINA_TZ)

    # 已结束直接返回
    if status == "finished":
        return "finished"

    # 已到开始时间
    if st <= now:
        hours_diff = (now - st).total_seconds() / 3600

        # 已经过了很久还没同步，判定为待更新
        if hours_diff >= 6:
            return "stale_not_started"

        # 时间已到，但还没结束，也没到待更新阈值，统一显示进行中
        return "running"

    # 还没到开始时间
    return "not_started"

def enrich_match_for_display(m):
    m.display_status = get_display_status(m)

    if m.start_time:
        try:
            if isinstance(m.start_time, str):
                dt_obj = datetime.fromisoformat(m.start_time.replace("Z", "+00:00"))
            else:
                dt_obj = m.start_time

            m.start_time_cn = dt_obj.astimezone(CHINA_TZ)
        except Exception:
            m.start_time_cn = m.start_time
    else:
        m.start_time_cn = None

    return m

# =========================
# API 接口
# =========================

@app.get("/api/matches")
def list_matches():
    session_db = SessionLocal()
    try:
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 20))
        page = max(page, 1)
        page_size = min(max(page_size, 1), 100)

        team_kw = request.args.get("team", "").strip()
        selected_date = request.args.get("date", "").strip()

        if team_kw or selected_date:
            query = session_db.query(Match).filter(Match.start_time.isnot(None))

            if team_kw:
                query = query.filter(or_(
                    Match.team_a.ilike(f"%{team_kw}%"),
                    Match.team_b.ilike(f"%{team_kw}%")
                ))

            if selected_date:
                query = query.filter(Match.start_time.like(f"{selected_date}%"))

            query = query.order_by(Match.start_time.desc())

            total = query.count()
            items = (
                query.offset((page - 1) * page_size)
                .limit(page_size)
                .all()
            )

        else:
            finished_matches = (
                session_db.query(Match)
                .filter(Match.start_time.isnot(None))
                .filter(Match.status == "finished")
                .order_by(Match.start_time.desc())
                .limit(30)
                .all()
            )

            upcoming_matches = (
                session_db.query(Match)
                .filter(Match.start_time.isnot(None))
                .filter(Match.status != "finished")
                .order_by(Match.start_time.asc())
                .limit(70)
                .all()
            )

            finished_matches = list(reversed(finished_matches))
            combined = finished_matches + upcoming_matches

            total = len(combined)
            start = (page - 1) * page_size
            end = start + page_size
            items = combined[start:end]

        return jsonify({
            "page": page,
            "page_size": page_size,
            "total": total,
            "items": [{
                "id": m.id,
                "source": m.source,
                "start_time": m.start_time,
                "league": m.league,
                "team_a": m.team_a,
                "team_b": m.team_b,
                "score_a": m.score_a,
                "score_b": m.score_b,
                "status": m.status,
                "bo": m.bo,
            } for m in items]
        })
    finally:
        session_db.close()

@app.get("/api/matches/<int:match_id>")
def match_detail(match_id: int):
    session_db = SessionLocal()
    try:
        m = session_db.query(Match).filter(Match.id == match_id).first()
        if not m:
            return jsonify({"error": "not found"}), 404

        return jsonify({
            "id": m.id,
            "source": m.source,
            "start_time": m.start_time,
            "league": m.league,
            "team_a": m.team_a,
            "team_b": m.team_b,
            "score_a": m.score_a,
            "score_b": m.score_b,
            "winner": m.winner,
            "status": m.status,
            "bo": m.bo,
            "raw_json": m.raw_json,
        })
    finally:
        session_db.close()

@app.get("/api/predict/<int:match_id>")
def predict_match(match_id: int):
    session_db = SessionLocal()
    try:
        m = session_db.query(Match).filter(Match.id == match_id).first()
        if not m:
            return jsonify({"error": "not found"}), 404
        if not m.team_a or not m.team_b:
            return jsonify({"error": "missing teams"}), 400

        feats = build_features_for_match(match_id)
        if not feats:
            return jsonify({"error": "no features"}), 400

        try:
            model, scaler, feature_names = _load_mlp_bundle()
        except Exception as e:
            return jsonify({"error": str(e)}), 500

        X = np.array([[feats[name] for name in feature_names]], dtype=np.float32)
        X = scaler.transform(X)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            p_a = float(model(X_tensor).item())

        p_b = 1.0 - p_a

        conf = min(
            1.0,
            (feats["h2h_cnt"] / 10.0) * 0.4
            + (min(feats["games_a"], feats["games_b"]) / 50.0) * 0.6
        )

        return jsonify({
            "match_id": match_id,
            "team_a": m.team_a,
            "team_b": m.team_b,
            "p_a": round(p_a, 4),
            "p_b": round(p_b, 4),
            "confidence": round(conf, 4),
            "features": feats,
            "model_type": "MLP"
        })
    finally:
        session_db.close()

@app.route("/api/import", methods=["GET", "POST"])
def import_matches():
    days = int(request.args.get("days", 7))
    past_days = int(request.args.get("past_days", 180))

    adapter = PandaScoreValorantAdapter(api_key=PANDASCORE_API_TOKEN)
    raw_list = adapter.fetch_matches(days=days, past_days=past_days)
    inserted, updated = upsert_matches(raw_list)

    return jsonify({
        "inserted": inserted,
        "updated": updated
    })

@app.route("/api/import_finished", methods=["GET", "POST"])
def import_finished():
    past_days = int(request.args.get("past_days", 180))

    adapter = PandaScoreValorantAdapter(api_key=PANDASCORE_API_TOKEN)
    raw_list = adapter.fetch_matches(days=0, past_days=past_days, status="finished")
    inserted, updated = upsert_matches(raw_list)

    return jsonify({
        "inserted": inserted,
        "updated": updated
    })

@app.get("/api/leagues")
def list_leagues():
    session_db = SessionLocal()
    try:
        rows = session_db.query(Match.league).filter(Match.league.isnot(None)).all()
        leagues = sorted({r[0] for r in rows if r[0]})
        return jsonify(leagues)
    finally:
        session_db.close()
        
@app.get("/api/reminders")
def get_reminders():
    if "user_id" not in session:
        return jsonify([])

    session_db = SessionLocal()
    try:
        reminders = (
            session_db.query(MatchReminder, Match)
            .join(Match, Match.id == MatchReminder.match_id)
            .filter(MatchReminder.user_id == session["user_id"])
            .filter(MatchReminder.reminded == 1)
            .all()
        )

        result = []
        for reminder, match in reminders:
            result.append({
                "id": reminder.id,
                "match_id": match.id,
                "match_text": f"{match.team_a} vs {match.team_b}",
                "league": match.league,
                "start_time": str(match.start_time) if match.start_time else "",
            })

        return jsonify(result)
    finally:
        session_db.close()

@app.get("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"teams": [], "players": []})

    try:
        team_results = _normalize_search_results(vlr_search("teams", q))
    except Exception:
        team_results = []

    try:
        player_results = _normalize_search_results(vlr_search("players", q))
    except Exception:
        player_results = []

    return jsonify({
        "teams": team_results,
        "players": player_results
    })

@app.route("/api/import_team/<team_source_id>", methods=["GET", "POST"])
def import_team(team_source_id: str):
    try:
        team, parsed = import_single_team_by_source_id(team_source_id)

        imported_players = 0
        for p in parsed["players"]:
            try:
                p_id = _extract_first(p, ["id", "player_id"])
                if p_id:
                    player = import_single_player_by_source_id(str(p_id))
                    if player:
                        session_db = SessionLocal()
                        try:
                            db_player = session_db.query(Player).filter(
                                Player.id == player.id
                            ).first()
                            if db_player:
                                db_player.team_id = team.id
                                session_db.commit()
                        finally:
                            session_db.close()

                        imported_players += 1
                        continue

                player_name = _extract_first(p, ["name", "nickname", "nickName", "handle"])
                if player_name:
                    player = import_player_by_name_and_bind_team(player_name, team)
                    if player:
                        imported_players += 1

            except Exception:
                continue

        return jsonify({
            "ok": True,
            "team_local_id": team.id if team else None,
            "team_name": team.name if team else None,
            "players_imported": imported_players
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/import_player/<player_source_id>", methods=["GET", "POST"])
def import_player(player_source_id: str):
    try:
        payload = vlr_get_player(player_source_id)
        player = upsert_player_from_vlr_payload(payload)

        return jsonify({
            "ok": True,
            "player_local_id": player.id if player else None,
            "player_name": player.nickname if player else None
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/import_players_for_all_teams", methods=["GET", "POST"])
def import_players_for_all_teams():
    limit = int(request.args.get("limit", 50))

    session_db = SessionLocal()
    try:
        teams = (
            session_db.query(Team)
            .order_by(Team.id.asc())
            .limit(limit)
            .all()
        )
    finally:
        session_db.close()

    if not teams:
        return jsonify({"error": "no local teams found"}), 404

    results = []
    total_players_imported = 0
    success_teams = 0
    failed_teams = 0

    for team in teams:
        try:
            imported_count = import_players_for_team_obj(team)
            total_players_imported += imported_count
            success_teams += 1

            results.append({
                "team_id": team.id,
                "source_team_id": team.source_team_id,
                "team_name": team.name,
                "players_imported": imported_count,
                "ok": True
            })
        except Exception as e:
            failed_teams += 1
            results.append({
                "team_id": team.id,
                "source_team_id": team.source_team_id,
                "team_name": team.name,
                "players_imported": 0,
                "ok": False,
                "error": str(e)
            })

    return jsonify({
        "ok": True,
        "teams_processed": len(teams),
        "success_teams": success_teams,
        "failed_teams": failed_teams,
        "total_players_imported": total_players_imported,
        "results": results
    })

@app.route("/api/import_players_for_selected_teams", methods=["POST"])
def import_players_for_selected_teams():
    data = request.get_json(silent=True) or {}
    team_ids = data.get("team_ids", [])

    if not isinstance(team_ids, list) or not team_ids:
        return jsonify({"error": "team_ids must be a non-empty list"}), 400

    session_db = SessionLocal()
    try:
        teams = session_db.query(Team).filter(Team.id.in_(team_ids)).all()
    finally:
        session_db.close()

    if not teams:
        return jsonify({"error": "no matching teams found"}), 404

    results = []
    total_players_imported = 0

    for team in teams:
        try:
            imported_count = import_players_for_team_obj(team)
            total_players_imported += imported_count

            results.append({
                "team_id": team.id,
                "source_team_id": team.source_team_id,
                "team_name": team.name,
                "players_imported": imported_count,
                "ok": True
            })
        except Exception as e:
            results.append({
                "team_id": team.id,
                "source_team_id": team.source_team_id,
                "team_name": team.name,
                "players_imported": 0,
                "ok": False,
                "error": str(e)
            })

    return jsonify({
        "ok": True,
        "teams_processed": len(teams),
        "total_players_imported": total_players_imported,
        "results": results
    })

@app.get("/api/teams")
def api_teams():
    session_db = SessionLocal()
    try:
        q = request.args.get("q", "").strip()
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 50))
        page = max(page, 1)
        page_size = min(max(page_size, 1), 200)

        query = session_db.query(Team)
        if q:
            query = query.filter(or_(
                Team.name.ilike(f"%{q}%"),
                Team.acronym.ilike(f"%{q}%")
            ))

        total = query.count()
        items = (
            query.order_by(Team.updated_at.desc().nullslast(), Team.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )

        return jsonify({
            "page": page,
            "page_size": page_size,
            "total": total,
            "items": [{
                "id": t.id,
                "source_team_id": t.source_team_id,
                "name": t.name,
                "slug": t.slug,
                "acronym": t.acronym,
                "region": t.region,
                "logo_url": t.logo_url
            } for t in items]
        })
    finally:
        session_db.close()

@app.get("/api/teams/<int:team_id>")
def api_team_detail(team_id: int):
    session_db = SessionLocal()
    try:
        team = session_db.query(Team).filter(Team.id == team_id).first()
        if not team:
            return jsonify({"error": "not found"}), 404

        players = (
            session_db.query(Player)
            .filter(Player.team_id == team.id)
            .order_by(Player.nickname.asc())
            .all()
        )

        return jsonify({
            "id": team.id,
            "source_team_id": team.source_team_id,
            "name": team.name,
            "slug": team.slug,
            "acronym": team.acronym,
            "region": team.region,
            "logo_url": team.logo_url,
            "players": [{
                "id": p.id,
                "source_player_id": p.source_player_id,
                "nickname": p.nickname,
                "real_name": p.real_name,
                "nationality": p.nationality,
                "role": p.role,
                "image_url": p.image_url
            } for p in players],
            "raw_json": team.raw_json
        })
    finally:
        session_db.close()

@app.get("/api/players")
def api_players():
    session_db = SessionLocal()
    try:
        q = request.args.get("q", "").strip()
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 50))
        page = max(page, 1)
        page_size = min(max(page_size, 1), 200)

        query = session_db.query(Player)

        if q:
            query = query.outerjoin(Team).filter(or_(
                Player.nickname.ilike(f"%{q}%"),
                Player.real_name.ilike(f"%{q}%"),
                Player.source_player_id.ilike(f"%{q}%"),
                Team.name.ilike(f"%{q}%")
            ))

        total = query.count()
        items = (
            query.order_by(Player.updated_at.desc().nullslast(), Player.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )

        return jsonify({
            "page": page,
            "page_size": page_size,
            "total": total,
            "items": [{
                "id": p.id,
                "source_player_id": p.source_player_id,
                "nickname": p.nickname,
                "real_name": p.real_name,
                "nationality": p.nationality,
                "role": p.role,
                "image_url": p.image_url,
                "team_id": p.team_id,
                "team_name": p.team.name if p.team else None
            } for p in items]
        })
    finally:
        session_db.close()

@app.get("/api/players/<int:player_id>")
def api_player_detail(player_id: int):
    session_db = SessionLocal()
    try:
        player = session_db.query(Player).filter(Player.id == player_id).first()
        if not player:
            return jsonify({"error": "not found"}), 404

        return jsonify({
            "id": player.id,
            "source_player_id": player.source_player_id,
            "nickname": player.nickname,
            "real_name": player.real_name,
            "nationality": player.nationality,
            "role": player.role,
            "image_url": player.image_url,
            "team": {
                "id": player.team.id,
                "name": player.team.name,
                "source_team_id": player.team.source_team_id
            } if player.team else None,
            "raw_json": player.raw_json
        })
    finally:
        session_db.close()

@app.route("/api/bootstrap_50_teams_with_players", methods=["GET", "POST"])
def bootstrap_50_teams_with_players():
    team_keywords = [
        "edg", "prx", "gen", "drx", "sen",
        "fnatic", "navi", "g2", "th", "t1",
        "100t", "c9", "fut", "liquid", "kru",
        "lev", "nrg", "zeta", "rrq", "dfm",
        "blg", "fpx", "nova", "wolves", "trace",
        "mibr", "furia", "loud", "ts", "talon"
    ]

    target_count = 50
    collected = {}
    search_debug = []

    for keyword in team_keywords:
        if len(collected) >= target_count:
            break

        try:
            results = _normalize_search_results(vlr_search("teams", keyword))
            search_debug.append({"keyword": keyword, "count": len(results)})
        except Exception:
            search_debug.append({"keyword": keyword, "count": 0})
            continue

        for item in results:
            if len(collected) >= target_count:
                break

            if not isinstance(item, dict):
                continue

            category = str(item.get("category", "")).lower()
            source_team_id = str(item.get("id") or "").strip()
            name = str(item.get("name") or "").strip()

            if not source_team_id or not name:
                continue

            if category and category != "teams":
                continue

            if source_team_id not in collected:
                collected[source_team_id] = {
                    "id": source_team_id,
                    "name": name,
                    "img": item.get("img")
                }

    imported_teams = []
    imported_players = []
    failed_teams = []

    for team_source_id, team_item in collected.items():
        try:
            team, _parsed = import_single_team_by_source_id(team_source_id)

            imported_teams.append({
                "source_team_id": team_source_id,
                "team_local_id": team.id,
                "team_name": team.name
            })

            import_players_for_team_obj(team)

            session_db = SessionLocal()
            try:
                team_players = session_db.query(Player).filter(Player.team_id == team.id).all()
                for player in team_players:
                    imported_players.append({
                        "source_player_id": player.source_player_id,
                        "player_local_id": player.id,
                        "nickname": player.nickname,
                        "team_name": team.name
                    })
            finally:
                session_db.close()

        except Exception as e:
            failed_teams.append({
                "source_team_id": team_source_id,
                "team_name": team_item.get("name"),
                "error": str(e)
            })

    unique_players = {}
    for p in imported_players:
        unique_players[p["source_player_id"]] = p
    imported_players = list(unique_players.values())

    return jsonify({
        "ok": True,
        "target_count": target_count,
        "searched_team_candidates": len(collected),
        "imported_teams_count": len(imported_teams),
        "imported_players_count": len(imported_players),
        "failed_teams_count": len(failed_teams),
        "search_debug": search_debug,
        "teams": imported_teams,
        "players": imported_players,
        "failed_teams": failed_teams
    })

# =========================
# 页面路由（HTML）
# =========================

@app.get("/")
def home():
    return matches_page()

@app.get("/matches")
def matches_page():
    session_db = SessionLocal()
    try:
        team_kw = request.args.get("team", "").strip()

        # 搜索时：直接按比赛战队名搜索，不分页
        if team_kw:
            items = (
                session_db.query(Match)
                .filter(Match.start_time.isnot(None))
                .filter(or_(
                    Match.team_a.ilike(f"%{team_kw}%"),
                    Match.team_b.ilike(f"%{team_kw}%")
                ))
                .order_by(Match.start_time.desc())
                .all()
            )

            for m in items:
                m.display_status = get_display_status(m)

                # 时间转中国时区
                if m.start_time:
                    try:
                        if isinstance(m.start_time, str):
                            dt_obj = datetime.fromisoformat(m.start_time.replace("Z", "+00:00"))
                        else:
                            dt_obj = m.start_time

                        m.start_time_cn = dt_obj.astimezone(CHINA_TZ)
                    except Exception:
                        m.start_time_cn = m.start_time
                else:
                    m.start_time_cn = None

        else:
            # 不再直接依赖数据库原始 status 分组
            all_matches = (
                session_db.query(Match)
                .filter(Match.start_time.isnot(None))
                .order_by(Match.start_time.desc())
                .all()
            )

            finished_matches = []
            upcoming_matches = []

            for m in all_matches:
                m.display_status = get_display_status(m)

                # 时间转中国时区
                if m.start_time:
                    try:
                        if isinstance(m.start_time, str):
                            dt_obj = datetime.fromisoformat(m.start_time.replace("Z", "+00:00"))
                        else:
                            dt_obj = m.start_time

                        m.start_time_cn = dt_obj.astimezone(CHINA_TZ)
                    except Exception:
                        m.start_time_cn = m.start_time
                else:
                    m.start_time_cn = None

                if m.display_status == "finished":
                    finished_matches.append(m)
                else:
                    upcoming_matches.append(m)

            # 已结束取最近30条，再反转保证时间衔接更自然
            finished_matches = list(reversed(finished_matches[:30]))

            # 未结束/待更新按时间升序取前70条
            upcoming_matches = sorted(
                upcoming_matches,
                key=lambda x: x.start_time or ""
            )[:70]

            items = finished_matches + upcoming_matches

        return render_template(
            "matches.html",
            matches=items,
            team_kw=team_kw
        )
    finally:
        session_db.close()

@app.get("/matches/<int:match_id>/view")
def match_view(match_id: int):
    session_db = SessionLocal()
    try:
        m = session_db.query(Match).filter(Match.id == match_id).first()
        if not m:
            return "Not Found", 404

        raw = {}
        try:
            raw = json.loads(m.raw_json) if m.raw_json else {}
        except Exception:
            pass

        comments = (
            session_db.query(MatchComment)
            .filter(MatchComment.match_id == match_id)
            .order_by(MatchComment.created_at.desc())
            .all()
        )

        is_reminded = False
        if "user_id" in session:
            reminder = session_db.query(MatchReminder).filter(
                MatchReminder.match_id == match_id,
                MatchReminder.user_id == session["user_id"]
            ).first()
            is_reminded = reminder is not None

        is_favorited = False
        if "user_id" in session:
            favorite = session_db.query(MatchFavorite).filter(
                MatchFavorite.match_id == match_id,
                MatchFavorite.user_id == session["user_id"]
            ).first()
            is_favorited = favorite is not None

        return render_template(
            "match_detail.html",
            match=m,
            raw=raw,
            comments=comments,
            is_reminded=is_reminded,
            is_favorited=is_favorited
        )
    finally:
        session_db.close()

@app.route("/matches/<int:match_id>/comment", methods=["POST"])
def add_match_comment(match_id: int):
    if "user_id" not in session:
        return redirect(url_for("login"))

    content = request.form.get("content", "").strip()
    if not content:
        return redirect(url_for("match_view", match_id=match_id))

    session_db = SessionLocal()
    try:
        comment = MatchComment(
            match_id=match_id,
            user_id=session["user_id"],
            content=content
        )
        session_db.add(comment)
        session_db.commit()

        return redirect(url_for("match_view", match_id=match_id))
    finally:
        session_db.close()

@app.route("/matches/<int:match_id>/reminder", methods=["POST"])
def toggle_match_reminder(match_id: int):
    if "user_id" not in session:
        return redirect(url_for("login"))

    session_db = SessionLocal()
    try:
        existing = session_db.query(MatchReminder).filter(
            MatchReminder.match_id == match_id,
            MatchReminder.user_id == session["user_id"]
        ).first()

        if existing:
            session_db.delete(existing)
        else:
            reminder = MatchReminder(
                match_id=match_id,
                user_id=session["user_id"]
            )
            session_db.add(reminder)

        session_db.commit()
        return redirect(url_for("match_view", match_id=match_id))
    finally:
        session_db.close()

@app.route("/matches/<int:match_id>/favorite", methods=["POST"])
def toggle_match_favorite(match_id: int):
    if "user_id" not in session:
        return redirect(url_for("login"))

    session_db = SessionLocal()
    try:
        existing = session_db.query(MatchFavorite).filter(
            MatchFavorite.match_id == match_id,
            MatchFavorite.user_id == session["user_id"]
        ).first()

        if existing:
            session_db.delete(existing)
        else:
            favorite = MatchFavorite(
                match_id=match_id,
                user_id=session["user_id"]
            )
            session_db.add(favorite)

        session_db.commit()
        return redirect(url_for("match_view", match_id=match_id))
    finally:
        session_db.close()

@app.get("/league/<path:league_name>")
def league_view(league_name: str):
    session_db = SessionLocal()
    try:
        items = (
            session_db.query(Match)
            .filter(Match.league == league_name)
            .order_by(Match.start_time.desc().nullslast())
            .limit(200)
            .all()
        )
        return render_template("league.html", league=league_name, matches=items)
    finally:
        session_db.close()

@app.get("/categories")
def categories_page():
    session_db = SessionLocal()
    try:
        rows = session_db.query(Match.league).filter(Match.league.isnot(None)).all()
        leagues = sorted({r[0] for r in rows if r[0]})

        grouped = {}
        for league in leagues:
            c = classify_league(league)
            level1 = c["level1"]
            level2 = c["level2"]

            if level1 not in grouped:
                grouped[level1] = {}

            if level2 not in grouped[level1]:
                grouped[level1][level2] = []

            grouped[level1][level2].append(league)

        return render_template("categories.html", grouped=grouped)
    finally:
        session_db.close()

@app.get("/teams")
def teams_page():
    session_db = SessionLocal()
    try:
        q = request.args.get("q", "").strip()
        query = session_db.query(Team)

        if q:
            query = query.filter(or_(
                Team.name.ilike(f"%{q}%"),
                Team.acronym.ilike(f"%{q}%")
            ))

        items = (
            query.order_by(Team.updated_at.desc().nullslast(), Team.id.desc())
            .limit(100)
            .all()
        )
        return render_template("teams.html", teams=items, q=q)
    finally:
        session_db.close()

@app.get("/teams/<int:team_id>/view")
def team_view(team_id: int):
    session_db = SessionLocal()
    try:
        team = session_db.query(Team).filter(Team.id == team_id).first()
        if not team:
            return "Team Not Found", 404

        players = (
            session_db.query(Player)
            .filter(Player.team_id == team.id)
            .order_by(Player.nickname.asc())
            .all()
        )

        raw = {}
        try:
            raw = json.loads(team.raw_json) if team.raw_json else {}
        except Exception:
            pass

        return render_template("team_detail.html", team=team, players=players, raw=raw)
    finally:
        session_db.close()

@app.get("/players")
def players_page():
    session_db = SessionLocal()
    try:
        q = request.args.get("q", "").strip()
        query = session_db.query(Player)

        if q:
            query = query.outerjoin(Team).filter(or_(
                Player.nickname.ilike(f"%{q}%"),
                Player.real_name.ilike(f"%{q}%"),
                Player.source_player_id.ilike(f"%{q}%"),
                Team.name.ilike(f"%{q}%")
            ))

        items = (
            query.order_by(Player.updated_at.desc().nullslast(), Player.id.desc())
            .limit(100)
            .all()
        )
        return render_template("players.html", players=items, q=q)
    finally:
        session_db.close()

@app.get("/players/<int:player_id>/view")
def player_view(player_id: int):
    session_db = SessionLocal()
    try:
        player = session_db.query(Player).filter(Player.id == player_id).first()
        if not player:
            return "Player Not Found", 404

        raw = {}
        try:
            raw = json.loads(player.raw_json) if player.raw_json else {}
        except Exception:
            pass

        return render_template("player_detail.html", player=player, raw=raw)
    finally:
        session_db.close()

@app.post("/api/reminders/<int:reminder_id>/dismiss")
def dismiss_reminder(reminder_id: int):
    if "user_id" not in session:
        return jsonify({"error": "unauthorized"}), 401

    session_db = SessionLocal()
    try:
        reminder = (
            session_db.query(MatchReminder)
            .filter(MatchReminder.id == reminder_id)
            .filter(MatchReminder.user_id == session["user_id"])
            .first()
        )

        if not reminder:
            return jsonify({"error": "not found"}), 404

        # 这里简单处理：删除这条提醒，避免重复显示
        session_db.delete(reminder)
        session_db.commit()

        return jsonify({"ok": True})
    finally:
        session_db.close()
# =========================
# 用户功能
# =========================

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()

    if not username or not password:
        return render_template("register.html", error="用户名或密码不能为空")

    session_db = SessionLocal()
    try:
        exists = session_db.query(User).filter(User.username == username).first()
        if exists:
            return render_template("register.html", error="用户名已存在")

        user = User(
            username=username,
            password_hash=generate_password_hash(password)
        )
        session_db.add(user)
        session_db.commit()

        return redirect(url_for("login"))
    finally:
        session_db.close()

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()

    session_db = SessionLocal()
    try:
        user = session_db.query(User).filter(User.username == username).first()
        if not user or not check_password_hash(user.password_hash, password):
            return render_template("login.html", error="用户名或密码错误")

        session["user_id"] = user.id
        session["username"] = user.username

        return redirect(url_for("home"))
    finally:
        session_db.close()

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user_id" not in session:
        return redirect(url_for("login"))

    session_db = SessionLocal()
    try:
        user = session_db.query(User).filter(User.id == session["user_id"]).first()
        if not user:
            session.clear()
            return redirect(url_for("login"))

        total_matches = session_db.query(Match).count()
        total_leagues = session_db.query(Match.league).filter(Match.league.isnot(None)).distinct().count()

        if user.created_at:
           created_at = user.created_at
           if created_at.tzinfo is None:
              created_at = created_at.replace(tzinfo=timezone.utc)
           days_joined = (datetime.now(timezone.utc) - created_at).days
        else:
            days_joined = 0

        message = None
        message_type = None

        if request.method == "POST":
            current_password = request.form.get("current_password", "").strip()
            new_password = request.form.get("new_password", "").strip()
            confirm_password = request.form.get("confirm_password", "").strip()

            if not check_password_hash(user.password_hash, current_password):
                message = "当前密码错误"
                message_type = "error"
            elif len(new_password) < 6:
                message = "新密码长度至少6位"
                message_type = "error"
            elif new_password != confirm_password:
                message = "两次输入的新密码不一致"
                message_type = "error"
            else:
                user.password_hash = generate_password_hash(new_password)
                session_db.commit()
                message = "密码修改成功"
                message_type = "success"

        user_posts = (
            session_db.query(Post)
            .filter(Post.user_id == session["user_id"])
            .order_by(Post.created_at.desc())
            .all()
        )

        liked_posts_data = (
            session_db.query(Post, User)
            .join(Like, Like.post_id == Post.id)
            .join(User, User.id == Post.user_id)
            .filter(Like.user_id == session["user_id"])
            .order_by(Post.created_at.desc())
            .all()
        )
        liked_posts = [{"post": post, "author": author} for post, author in liked_posts_data]

        my_reminders_data = (
            session_db.query(MatchReminder, Match)
            .join(Match, Match.id == MatchReminder.match_id)
            .filter(MatchReminder.user_id == session["user_id"])
            .order_by(Match.start_time.desc().nullslast())
            .all()
        )

        my_reminders = []
        for reminder, match in my_reminders_data:
            enrich_match_for_display(match)
            my_reminders.append({
                "reminder": reminder,
                "match": match
            })

        my_favorites_data = (
            session_db.query(MatchFavorite, Match)
            .join(Match, Match.id == MatchFavorite.match_id)
            .filter(MatchFavorite.user_id == session["user_id"])
            .order_by(MatchFavorite.created_at.desc())
            .all()
        )

        my_favorites = []
        for favorite, match in my_favorites_data:
            enrich_match_for_display(match)
            my_favorites.append({
                "favorite": favorite,
                "match": match
            })

        return render_template(
            "profile.html",
            user=user,
            total_matches=total_matches,
            total_leagues=total_leagues,
            predictions_made=0,
            days_joined=days_joined,
            message=message,
            message_type=message_type,
            user_posts=user_posts,
            liked_posts=liked_posts,
            my_reminders=my_reminders,
            my_favorites=my_favorites
        )
    finally:
        session_db.close()

@app.route("/profile/update", methods=["POST"])
def update_profile():
    if "user_id" not in session:
        return redirect(url_for("login"))

    new_username = request.form.get("username", "").strip()

    if len(new_username) < 2:
        return redirect(url_for("profile"))

    session_db = SessionLocal()
    try:
        user = session_db.query(User).filter(User.id == session["user_id"]).first()
        if not user:
            return redirect(url_for("login"))

        existing = session_db.query(User).filter(
            User.username == new_username,
            User.id != session["user_id"]
        ).first()

        if existing:
            return render_template(
                "profile.html",
                user=user,
                total_matches=session_db.query(Match).count(),
                total_leagues=session_db.query(Match.league).filter(Match.league.isnot(None)).distinct().count(),
                predictions_made=0,
                days_joined=(datetime.utcnow() - user.created_at).days if user.created_at else 0,
                profile_message="该用户名已被使用",
                profile_message_type="error"
            )

        user.username = new_username
        session_db.commit()
        session["username"] = new_username

        return render_template(
            "profile.html",
            user=user,
            total_matches=session_db.query(Match).count(),
            total_leagues=session_db.query(Match.league).filter(Match.league.isnot(None)).distinct().count(),
            predictions_made=0,
            days_joined=(datetime.utcnow() - user.created_at).days if user.created_at else 0,
            profile_message="用户名修改成功",
            profile_message_type="success"
        )
    finally:
        session_db.close()

@app.route("/profile/avatar", methods=["POST"])
def upload_avatar():
    if "user_id" not in session:
        return redirect(url_for("login"))

    if "avatar" not in request.files:
        return redirect(url_for("profile"))

    avatar = request.files["avatar"]
    if not avatar or not avatar.filename:
        return redirect(url_for("profile"))

    ext = os.path.splitext(avatar.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
        return redirect(url_for("profile"))

    upload_dir = os.path.join(os.path.dirname(__file__), "static", "uploads", "avatars")
    os.makedirs(upload_dir, exist_ok=True)

    filename = f"avatar_{session['user_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
    filepath = os.path.join(upload_dir, filename)
    avatar.save(filepath)

    session_db = SessionLocal()
    try:
        user = session_db.query(User).filter(User.id == session["user_id"]).first()
        if user:
            user.avatar_url = f"/static/uploads/avatars/{filename}"
            session_db.commit()
    finally:
        session_db.close()

    return redirect(url_for("profile"))

# =========================
# 社区功能路由
# =========================

@app.route("/community")
def community():
    page = request.args.get("page", 1, type=int)
    page_size = 10

    session_db = SessionLocal()
    try:
        total_posts = session_db.query(Post).count()
        total_users = session_db.query(User).count()

        posts = (
            session_db.query(Post)
            .order_by(Post.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
            .all()
        )

        if "user_id" in session:
            user_likes = (
                session_db.query(Like.post_id)
                .filter(Like.user_id == session["user_id"])
                .all()
            )
            liked_post_ids = {like.post_id for like in user_likes}
            for post in posts:
                post.user_liked = post.id in liked_post_ids
        else:
            for post in posts:
                post.user_liked = False

        total_pages = (total_posts + page_size - 1) // page_size

        return render_template(
            "community.html",
            posts=posts,
            page=page,
            total_pages=total_pages,
            total_posts=total_posts,
            total_users=total_users
        )
    finally:
        session_db.close()

@app.route("/community/new", methods=["GET", "POST"])
def create_post():
    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "GET":
        return render_template("create_post.html")

    title = request.form.get("title", "").strip()
    content = request.form.get("content", "").strip()

    if len(title) < 2:
        return render_template("create_post.html", error="标题至少2个字符", title=title, content=content)
    if len(content) < 10:
        return render_template("create_post.html", error="内容至少10个字符", title=title, content=content)

    image_url = None
    if "image" in request.files:
        image = request.files["image"]
        if image and image.filename:
            upload_dir = os.path.join(os.path.dirname(__file__), "static", "uploads")
            os.makedirs(upload_dir, exist_ok=True)

            ext = os.path.splitext(image.filename)[1].lower()
            if ext in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
                filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{session['user_id']}{ext}"
                filepath = os.path.join(upload_dir, filename)
                image.save(filepath)
                image_url = f"/static/uploads/{filename}"

    session_db = SessionLocal()
    try:
        post = Post(
            user_id=session["user_id"],
            title=title,
            content=content,
            image_url=image_url
        )
        session_db.add(post)
        session_db.commit()

        return redirect(url_for("community"))
    finally:
        session_db.close()

@app.route("/community/post/<int:post_id>")
def post_detail(post_id):
    session_db = SessionLocal()
    try:
        post = session_db.query(Post).filter(Post.id == post_id).first()
        if not post:
            return "帖子不存在", 404

        post.view_count += 1
        session_db.commit()

        comments = (
            session_db.query(Comment)
            .filter(Comment.post_id == post_id)
            .order_by(Comment.created_at.asc())
            .all()
        )

        user_liked = False
        if "user_id" in session:
            like = session_db.query(Like).filter(
                Like.post_id == post_id,
                Like.user_id == session["user_id"]
            ).first()
            user_liked = like is not None

        return render_template(
            "post_detail.html",
            post=post,
            comments=comments,
            user_liked=user_liked
        )
    finally:
        session_db.close()

@app.route("/community/post/<int:post_id>/like")
def like_post(post_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    session_db = SessionLocal()
    try:
        existing = session_db.query(Like).filter(
            Like.post_id == post_id,
            Like.user_id == session["user_id"]
        ).first()

        if existing:
            session_db.delete(existing)
        else:
            like = Like(post_id=post_id, user_id=session["user_id"])
            session_db.add(like)

        session_db.commit()
        return redirect(url_for("post_detail", post_id=post_id))
    finally:
        session_db.close()

@app.route("/community/post/<int:post_id>/comment", methods=["POST"])
def add_comment(post_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    content = request.form.get("content", "").strip()
    if not content:
        return redirect(url_for("post_detail", post_id=post_id))

    session_db = SessionLocal()
    try:
        comment = Comment(
            post_id=post_id,
            user_id=session["user_id"],
            content=content
        )
        session_db.add(comment)
        session_db.commit()

        return redirect(url_for("post_detail", post_id=post_id))
    finally:
        session_db.close()

@app.route("/community/post/<int:post_id>/delete", methods=["POST"])
def delete_post(post_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    session_db = SessionLocal()
    try:
        post = session_db.query(Post).filter(Post.id == post_id).first()
        if not post:
            return "帖子不存在", 404

        if post.user_id != session["user_id"]:
            return "无权删除", 403

        session_db.delete(post)
        session_db.commit()

        return redirect(url_for("community"))
    finally:
        session_db.close()

@app.route("/community/post/<int:post_id>/edit", methods=["GET", "POST"])
def edit_post(post_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    session_db = SessionLocal()
    try:
        post = session_db.query(Post).filter(Post.id == post_id).first()
        if not post:
            return "帖子不存在", 404

        if post.user_id != session["user_id"]:
            return "无权编辑", 403

        if request.method == "GET":
            return render_template("edit_post.html", post=post)

        title = request.form.get("title", "").strip()
        content = request.form.get("content", "").strip()

        if len(title) < 2:
            return render_template("edit_post.html", post=post, error="标题至少2个字符")
        if len(content) < 10:
            return render_template("edit_post.html", post=post, error="内容至少10个字符")

        post.title = title
        post.content = content
        session_db.commit()

        return redirect(url_for("post_detail", post_id=post_id))
    finally:
        session_db.close()

# =========================
# 程序入口
# =========================

if __name__ == "__main__":
    should_start_scheduler = (not app.debug) or os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if should_start_scheduler:
        start_scheduler()

    app.run(debug=True, host="127.0.0.1", port=5000)
