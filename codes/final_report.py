"""최종 보고서의 추가 분석과 그림. 모델·분할은 codes/switch_prediction.ipynb와 같다.

프로젝트 폴더에서 실행: python final_report.py  → report/*.svg, report/분석 결과.txt
"""
import re
from contextlib import redirect_stdout
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from codes.champions_switch import BASE, FEATURES, SEED, TURNS, load_rows
from codes.compare_features import compare

OUT = BASE / "report"
COST = 3  # 대표 기준: 교체를 놓치는 손해 = 헛된 대비의 3배
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "font.size": 9, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "svg.fonttype": "path"})


def pick_threshold(y, s, cost):
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    loss = np.rint(fpr * (y == 0).sum()) + cost * np.rint((1 - tpr) * (y == 1).sum())
    return thr[np.flatnonzero(loss == loss.min())[0]]


def cost_per_100(y, pred, cost):
    return 100 * ((pred & (y == 0)).sum() + cost * (~pred & (y == 1)).sum()) / len(y)


def main():
    df, sample, _, _ = load_rows(6000)
    df["direct"] = (df.y.eq(1) & ~df.event.str.startswith("|move")).astype(int)
    df["pivot"] = df.y - df.direct
    train, val, test = [df[df.split.eq(s)] for s in ("train", "val", "test")]
    yv, yt = val.y.values, test.y.values

    lin = LinearRegression().fit(train[FEATURES], train.y)
    models = {
        "로지스틱 회귀": make_pipeline(StandardScaler(), LogisticRegression()),
        "의사결정나무": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=401)),
        "랜덤포레스트": RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=SEED),
    }
    scores = {"선형회귀": (lin.predict(val[FEATURES]), lin.predict(test[FEATURES]))}
    for name, m in models.items():
        m.fit(train[FEATURES], train.y)
        scores[name] = tuple(m.predict_proba(d[FEATURES])[:, 1] for d in (val, test))
    logit = models["로지스틱 회귀"]
    p_va, p_te = scores["로지스틱 회귀"]
    cut = pick_threshold(yv, p_va, COST)
    flag = p_te >= cut

    print("## 1. 테스트 성능과 95% 신뢰구간 (테스트 경기 1,000회 복원추출)")
    _, inv = np.unique(test.game.values, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    cuts = {n: pick_threshold(yv, a, COST) for n, (a, _) in scores.items()}
    rng, boot = np.random.default_rng(SEED), []
    for _ in range(1000):
        i = np.concatenate([rows_of[k] for k in rng.integers(0, len(rows_of), len(rows_of))])
        y, r = yt[i], {}
        for n, (_, b) in scores.items():
            r[n, "AUC"] = roc_auc_score(y, b[i])
            r[n, "비용 감소율"] = 1 - cost_per_100(y, b[i] >= cuts[n], COST) / cost_per_100(y, np.zeros(len(y), bool), COST)
        for k in ("AUC", "비용 감소율"):
            r["랜덤포레스트−로지스틱", k] = r["랜덤포레스트", k] - r["로지스틱 회귀", k]
        boot.append(r)
    print(pd.DataFrame(boot).quantile([0.025, 0.975]).T.round(5).to_string())
    print(pd.DataFrame({n: {"검증 AUC": roc_auc_score(yv, a), "테스트 AUC": roc_auc_score(yt, b),
                            **{f"비용 {c}배": cost_per_100(yt, b >= pick_threshold(yv, a, c), c) for c in (1, 2, 3)}}
                        for n, (a, b) in scores.items()}).T.round(3).to_string())

    print(f"\n## 2. 로지스틱 회귀, {COST}배 기준 (임계값 {cut:.3f}, 이론값 {1 / (1 + COST):.3f})")
    tn, fp, fn, tp = confusion_matrix(yt, flag).ravel()
    print(f"TN {tn} FP {fp} FN {fn} TP {tp} | 정확도 {(tp + tn) / len(yt):.3f} (항상 교체 안 함 {1 - yt.mean():.3f}) "
          f"| 재현율 {tp / (tp + fn):.3f} 정밀도 {tp / (tp + fp):.3f}")
    print("재현율: 바로 교체 %.3f, 공격 후 교체 %.3f" % tuple(flag[test[c].eq(1).values].mean() for c in ("direct", "pivot")))

    print("\n## 3. 비교 기준: 항상 공격, 항상 대비, 검증 데이터로 고른 단순 규칙")
    conds = {"상성 불리": lambda d: d.disadvantage.eq(1), "상성 유리 아님": lambda d: d.advantage.eq(0),
             "교체 가능 2마리": lambda d: d.bench.eq(2), "나온 지 2~3턴": lambda d: d.turns_in.isin([2, 3]),
             "랭크 상승 없음": lambda d: d[["atk", "def", "spa", "spd", "spe"]].le(0).all(axis=1),
             "받아낼 벤치": lambda d: d.bench_safe.eq(1)}
    apply = lambda d, names: np.logical_and.reduce([conds[n](d).values for n in names])
    rules = [c for k in range(1, len(conds) + 1) for c in combinations(conds, k)]
    for cost in (1, 2, 3, 4, 5, 6):
        best = min(rules, key=lambda r: cost_per_100(yv, apply(val, r), cost))
        print(f"{cost}배: 항상 공격 {100 * cost * yt.mean():.2f} / 항상 대비 {100 * (1 - yt.mean()):.2f} / "
              f"규칙 {cost_per_100(yt, apply(test, best), cost):.2f} {best} / 로지스틱 "
              f"{cost_per_100(yt, p_te >= pick_threshold(yv, p_va, cost), cost):.2f} (임계값 {pick_threshold(yv, p_va, cost):.3f})")

    hot = ("상성 불리", "교체 가능 2마리", "나온 지 2~3턴")
    print(f"표 5 첫 상황만 대비({COST}배): {cost_per_100(yt, apply(test, hot), COST):.2f}, 전체 턴의 {apply(test, hot).mean():.3f}")

    print("\n## 4. 상황별 교체율 (상황표는 학습+검증으로 만들고 테스트로 확인)")
    dev, rows = df[df.split.ne("test")], []
    stage = lambda d: np.select([d.turns_in.eq(1), d.turns_in.le(3)], ["1턴", "2~3턴"], "4턴 이상")
    boosted = lambda d: d[["atk", "spa"]].gt(0).any(axis=1)
    parts = {"dev": dev.assign(stage=stage(dev), up=boosted(dev)),
             "test": test.assign(stage=stage(test), up=boosted(test), p=p_te)}
    keys = ["disadvantage", "bench", "stage"]
    a = parts["dev"].groupby(keys).y.agg(["mean", "size"])
    b = parts["test"].groupby(keys).agg(test=("y", "mean"), n_test=("y", "size"), pred=("p", "mean"))
    table = a.join(b)
    table["손익분기 배수"] = (1 - table["mean"]) / table["mean"]
    print(table.sort_values("mean", ascending=False).round(3).to_string())
    for name, f in {"공격·특수공격 상승": lambda d: d.up, "공격 또는 특수공격 하락": lambda d: d[["atk", "spa"]].lt(0).any(axis=1)}.items():
        r = [parts[k][f(parts[k])].y for k in parts]
        print(f"{name}: 학습+검증 {r[0].mean():.3f} ({len(r[0])}행), 테스트 {r[1].mean():.3f} ({len(r[1])}행)")

    print("\n## 5. 사례 전/후 비교 (상성 중립, 교체 가능 2마리, HP 87%, 능력치 변화 없음에서 출발)")
    calm = dict.fromkeys(FEATURES, 0) | {"bench": 2, "hp": 87}
    row = lambda t: pd.DataFrame([t])[FEATURES]
    near = df[df.advantage.eq(0) & df.bench.eq(2)]
    still = near[["atk", "def", "spa", "spd", "spe"]].eq(0).all(axis=1)
    for name, change, m in (
            ("방금 나옴", {}, still & near.disadvantage.eq(0) & near.turns_in.eq(1)),
            ("방금 나옴 + 상성 불리", {"disadvantage": 1}, still & near.disadvantage.eq(1) & near.turns_in.eq(1)),
            ("2턴째", {"turns_2": 1}, still & near.disadvantage.eq(0) & near.turns_in.eq(2)),
            ("2턴째 + 상성 불리", {"turns_2": 1, "disadvantage": 1}, still & near.disadvantage.eq(1) & near.turns_in.eq(2)),
            ("2턴째 + 특수공격 -2", {"turns_2": 1, "spa": -2}, near.disadvantage.eq(0) & near.turns_in.eq(2) & near.spa.le(-2))):
        print(f"{name}: 로지스틱 {logit.predict_proba(row(calm | change))[0, 1]:.3f}, "
              f"선형 {lin.predict(row(calm | change))[0]:.3f}, 비슷한 실제 턴 {near.y[m].mean():.3f} ({m.sum()}행)")

    print("\n## 6. 점검: 확률 보정, 처음 보는 플레이어, 경기 초반, HP, 능력치")
    cal = pd.DataFrame({"예측": p_te, "실제": yt}).groupby(pd.qcut(p_te, 10, labels=False)).mean()
    print(cal.round(3).T.to_string(), "\n최대 차이", (cal.예측 - cal.실제).abs().max().round(3))
    logs = sample.set_index("id").log
    who = lambda g, s: re.search(rf"\|player\|p{s}\|([^|\n]+)", logs[g])[1].lower()
    players = pd.Series({k: who(*k) for k in df[["game", "side"]].drop_duplicates().itertuples(index=False, name=None)})
    known = set(players[[k[0] in set(train.game) for k in players.index]])
    seen = np.array([players[k] in known for k in zip(test.game, test.side)])
    print(f"학습에도 나온 플레이어의 행 {seen.mean():.3f}, AUC {roc_auc_score(yt[seen], p_te[seen]):.3f} / "
          f"처음 보는 플레이어 AUC {roc_auc_score(yt[~seen], p_te[~seen]):.3f}")
    first = test.turn.eq(1).values
    print(f"1턴 AUC {roc_auc_score(yt[first], p_te[first]):.3f}, 2턴 이후 {roc_auc_score(yt[~first], p_te[~first]):.3f}")
    print(df.groupby(pd.cut(df.hp, [-0.1, 30, 60, 100]), observed=True)[["y", "direct", "pivot"]].mean().round(3).to_string())
    for s in ("atk", "def", "spa", "spd", "spe"):
        print(s, df.groupby(df[s].clip(-2, 2)).y.mean().round(3).to_dict())

    print("\n## 7. 변수 묶음별 검증 AUC (처음 3,000경기, 테스트 몫 제외, 10회 반복 분할)")
    base = [f for f in FEATURES if f not in ("bench_safe", "bench_hits", "prev_switches", *TURNS)]
    bench = base + ["bench_safe", "bench_hits"]
    small = load_rows(3000)[0]
    print(compare(small, {"시작 11개": base + ["accuracy", "evasion"], "벤치": bench, "벤치+교체 횟수": bench + ["prev_switches"],
                          "벤치+턴 수": bench + TURNS, "최종": FEATURES}).round(4).to_string())

    # 그림 1: 상황별 교체율
    groups = {
        "타입 상성": [("불리", df.disadvantage.eq(1)), ("불리 아님", df.disadvantage.eq(0))],
        "교체 가능 수": [("2마리", df.bench.eq(2)), ("1마리", df.bench.eq(1))],
        "나와 있던 턴": [("1턴", df.turns_in.eq(1)), ("2턴", df.turns_in.eq(2)), ("3턴", df.turns_in.eq(3)), ("4턴+", df.turns_in.ge(4))],
        "특수공격 변화": [("-2 이하", df.spa.le(-2)), ("-1", df.spa.eq(-1)), ("0", df.spa.eq(0)), ("+1", df.spa.eq(1)), ("+2 이상", df.spa.ge(2))],
        "HP": [("30% 이하", df.hp.le(30)), ("30~60%", df.hp.gt(30) & df.hp.le(60)), ("60% 초과", df.hp.gt(60))],
    }
    fig, axes = plt.subplots(1, 5, figsize=(6.3, 1.95), sharey=True, gridspec_kw={"width_ratios": [len(g) + 0.6 for g in groups.values()]})
    for ax, (title, g) in zip(axes, groups.items()):
        v = [100 * df.y[m].mean() for _, m in g]
        ax.bar(range(len(g)), v, width=0.62, color=BLUE)
        for x, h in enumerate(v):
            ax.text(x, h + 0.8, f"{h:.1f}", ha="center", fontsize=7, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.axhline(100 * df.y.mean(), ls=(0, (3, 2)), lw=0.8, color=MUTED, zorder=0)
        ax.set_xticks(range(len(g)), [n.replace(" ", "\n") for n, _ in g], fontsize=6.6)
        ax.set_title(title, fontsize=8.2); ax.tick_params(length=0); ax.set_ylim(0, 34); ax.set_xlim(-0.6, len(g) - 0.4)
    axes[0].set_ylabel("교체율 (%)", fontsize=7.5); axes[0].tick_params(axis="y", labelsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.7); fig.savefig(OUT / "fig1.svg"); plt.close(fig)

    # 그림 2: ROC 곡선과 손해 배수별 비용
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})
    for n, color in (("랜덤포레스트", ORANGE), ("로지스틱 회귀", BLUE)):
        fpr, tpr, _ = roc_curve(yt, scores[n][1])
        l.plot(fpr, tpr, color=color, lw=1.6, label=f"{n} {roc_auc_score(yt, scores[n][1]):.3f}")
    l.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.8, color=MUTED, label="기준 모델 0.500")
    l.plot(fp / (fp + tn), tp / (tp + fn), "o", ms=6, color=BLUE, mec="white", mew=1.2)
    l.annotate("3배 기준", (fp / (fp + tn), tp / (tp + fn)), xytext=(0.015, 0.47), fontsize=7.5, color=INK)
    l.set(xlabel="1 - 특이도 (FPR)", ylabel="재현율 (TPR)", title="(가) ROC 곡선과 AUC", xlim=(0, 1), ylim=(0, 1.01))
    l.legend(frameon=False, fontsize=7, loc="lower right", handlelength=1.4)
    xs = np.arange(1, 8.01, 0.25)
    r.plot(xs, [cost_per_100(yt, p_te >= pick_threshold(yv, p_va, c), c) for c in xs], color=BLUE, lw=1.8)
    r.plot(xs, 100 * xs * yt.mean(), color=ORANGE, lw=1.4)
    r.axhline(100 * (1 - yt.mean()), color=MUTED, lw=1.2, ls=(0, (3, 2)))
    r.text(5.05, 88, "항상 대비", fontsize=7.5, ha="right"); r.text(6.35, 107, "항상 공격", fontsize=7.5, ha="right")
    r.text(6.3, 55, "로지스틱 회귀", fontsize=7.5)
    r.set(xlabel="교체를 놓친 손해 ÷ 헛된 대비의 손해 (배)", ylabel="판단 100번당 비용", title="(나) 손해 배수별 비용",
          xlim=(1, 8), ylim=(0, 125), xticks=range(1, 9))
    for ax in (l, r):
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=7, length=0)
        ax.xaxis.label.set_size(7.5); ax.yaxis.label.set_size(7.5); ax.title.set_size(8.8)
    fig.tight_layout(pad=0.3, w_pad=1.6); fig.savefig(OUT / "fig2.svg"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with open(OUT / "분석 결과.txt", "w") as f, redirect_stdout(f):
        main()
