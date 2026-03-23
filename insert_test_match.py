from datetime import datetime, timedelta, timezone
from db import SessionLocal
from models import Match

session = SessionLocal()

try:
    m = Match(
        source="test",
        source_match_id="test_reminder_001",
        start_time=datetime.now(timezone.utc) + timedelta(minutes=15),
        league="测试联赛 / 提醒功能",
        team_a="Test Alpha",
        team_b="Test Beta",
        score_a=0,
        score_b=0,
        winner=None,
        status="not_started",
        bo=3,
        raw_json='{"test": true}'
    )
    session.add(m)
    session.commit()
    print("插入成功, match_id =", m.id, "start_time =", m.start_time)
finally:
    session.close()