"""Compare feature sets by validation AUC over repeated game-level splits.

The fixed test games (split == "test") are never used here; they are kept for one final evaluation.
Run from the project directory: python compare_features.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codes.champions_switch import FEATURES, FIELD, SEED, load_rows

MODELS = {
    "로지스틱": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
    "랜덤포레스트": lambda: RandomForestClassifier(n_estimators=200, max_depth=8, n_jobs=-1, random_state=SEED),
}


def splits(df, n=10, val_share=0.25):
    """Yield (train, val) from the non-test games; 75/25 keeps the notebook's 60/20 ratio."""
    dev = df[df.split.ne("test")]
    games = np.sort(dev.game.unique())
    for seed in range(n):
        val_games = np.random.default_rng(seed).choice(games, round(len(games) * val_share), replace=False)
        is_val = dev.game.isin(val_games)
        yield dev[~is_val], dev[is_val]


def compare(df, sets, n=10):
    """Per model and feature set: mean/std validation AUC, and the paired gain over the first set."""
    rows = []
    for seed, (train, val) in enumerate(splits(df, n)):
        assert not set(train.game) & set(val.game) and not val.split.eq("test").any()
        for set_name, cols in sets.items():
            for model_name, make in MODELS.items():
                model = make().fit(train[cols], train.y)
                rows.append((model_name, set_name, seed, roc_auc_score(val.y, model.predict_proba(val[cols])[:, 1])))
    auc = pd.DataFrame(rows, columns=["모델", "변수", "seed", "auc"]).pivot_table(
        index=["모델", "seed"], columns="변수", values="auc")[list(sets)]
    gain = auc.sub(auc.iloc[:, 0], axis=0)
    return pd.concat({
        "평균 AUC": auc.groupby(level=0).mean().stack(),
        "표준편차": auc.groupby(level=0).std().stack(),
        "기준 대비 평균 차이": gain.groupby(level=0).mean().stack(),
        "차이 최소": gain.groupby(level=0).min().stack(),
        "차이 최대": gain.groupby(level=0).max().stack(),
        "오른 분할 수": (gain > 0).groupby(level=0).sum().stack(),
    }, axis=1).reindex(list(sets), level=1)


if __name__ == "__main__":
    df = load_rows(3000)[0]  # variables were chosen on the first 3,000 games; their test part stays unused
    base = FEATURES
    sets = {
        "채택 15열": base,
        "+설치기 2": base + ["rocks", "hazard_other"],
        "+상태이상 2": base + ["toxic", "status_other"],
        "+보여 준 기술 2": base + ["foe_move_threat", "own_move_threat"],
        "+셋 다 6": base + FIELD,
    }
    pd.set_option("display.width", 200)
    print(compare(df, sets).round(4).to_string())
