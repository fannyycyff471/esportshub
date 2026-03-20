import os
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from db import SessionLocal
from models import Match
from ml.features import _team_stats_before, _h2h_before

MODEL_PATH = os.path.join("ml", "mlp_model.pth")
SCALER_PATH = os.path.join("ml", "mlp_scaler.pkl")


FEATURES = [
    "winrate_a",
    "winrate_b",
    "games_a",
    "games_b",
    "h2h_cnt",
    "h2h_winrate_a",
]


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

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    finally:
        s.close()


def main():
    X, y = build_dataset(limit=5000)
    print("dataset:", X.shape, y.shape)

    if len(y) < 50:
        print("样本量太少，无法训练 MLP")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    joblib.dump({"scaler": scaler, "features": FEATURES}, SCALER_PATH)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    model = MLP(input_dim=X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 50
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs}, loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        probs = model(X_test_t).numpy().flatten()

    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print("MLP accuracy =", acc)
    print("MLP auc =", auc)

    torch.save(model.state_dict(), MODEL_PATH)
    print("saved model ->", MODEL_PATH)
    print("saved scaler ->", SCALER_PATH)


if __name__ == "__main__":
    main()