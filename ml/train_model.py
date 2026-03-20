from __future__ import annotations
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

from db import SessionLocal
from models import Match
from ml.features import _team_stats_before, _h2h_before


FEATURES = ["winrate_a", "winrate_b", "games_a", "games_b", "h2h_cnt", "h2h_winrate_a"]
MODEL_PATH = "ml/model.joblib"


def build_dataset(limit: int = 5000):
    s = SessionLocal()
    try:
        q = (
            s.query(Match)
            .filter(Match.status == "finished")
            .filter(Match.winner.in_(["A", "B"]))
            .filter(Match.team_a.isnot(None))
            .filter(Match.team_b.isnot(None))
            .order_by(Match.start_time.asc())
            .limit(limit)
        )
        matches = q.all()

        X = []
        y = []

        for m in matches:
            before_time = m.start_time
            a = m.team_a
            b = m.team_b

            a_stats = _team_stats_before(s, a, before_time)
            b_stats = _team_stats_before(s, b, before_time)
            h2h_cnt, h2h_a_wins = _h2h_before(s, a, b, before_time)

            x = [
                a_stats.winrate,
                b_stats.winrate,
                a_stats.games,
                b_stats.games,
                h2h_cnt,
                (h2h_a_wins / h2h_cnt) if h2h_cnt > 0 else 0.5,
            ]
            X.append(x)
            y.append(1 if m.winner == "A" else 0)

        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)
        return X, y
    finally:
        s.close()


def main():
    X, y = build_dataset(limit=5000)
    print("dataset:", X.shape, y.shape)

    if len(y) < 50:
        print("WARNING: 数据量偏少，建议多导入一些比赛再训练。")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)

    p = model.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)

    print("acc =", accuracy_score(y_test, pred))
    print("auc =", roc_auc_score(y_test, p))

    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print("saved ->", MODEL_PATH)


if __name__ == "__main__":
    main()
