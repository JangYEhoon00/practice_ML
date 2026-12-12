"""교체를 읽은 턴과 놓친 턴의 승률 비교. 실행: python win_rate.py → report/승률 비교.txt

비교 기준은 결과를 보기 전에 정했다. 관찰 자료라서 보정 후의 차이도 원인이라고 단정할 수 없다.
"""
import re
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codes.champions_switch import BASE, MOVES, PIVOT, SEED, hp_pct, load_rows

STATE = ["disadvantage", "advantage", "atk", "def", "spa", "spd", "spe", "bench", "hp", "turns_in"]
EXTRA = ["bench_seen_op", "bench_safe_op", "bench_hits_op", "bench_safe_me", "bench_hits_me"]  # 점검용
CONTROL = ["rating_diff", "turn", "team_me", "team_op", *(f"{c}_{w}" for c in STATE for w in ("me", "op"))]
BOOT = 500


def team_hp(log):
    """{턴: (p1, p2)} 턴 시작 때 세 마리의 HP 합. 아직 안 나온 포켓몬은 100으로 센다."""
    hp, active, out = [{}, {}], ["", ""], {}
    for line in log.splitlines():
        a = line.split("|")[1:]
        if len(a) < 2:
            continue
        if a[0] == "turn":
            out[int(a[1])] = tuple(sum(h.values()) + 100 * (3 - len(h)) for h in hp)
        elif re.match(r"p[12]a?: ", a[1]):
            i, name = int(a[1][1]) - 1, a[1].split(": ", 1)[1]
            if a[0] in ("switch", "drag"):
                hp[i][name] = hp_pct(a[3])
            elif a[0] in ("-damage", "-heal", "-sethp"):
                hp[i][name] = hp_pct(a[2])
            elif a[0] == "faint":
                hp[i][name] = 0
    return out


def result(block, me):
    """내 공격이 새로 나온 포켓몬에게 어떻게 됐는지."""
    lines = block.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith(f"|move|p{me}a: "))
    foe = f"p{3 - me}a: "
    for l in lines[start + 1:]:
        if l.startswith(("|move|", "|switch|", "|upkeep")) or l in ("", "|"):
            break
        if l.startswith((f"|-resisted|{foe}", f"|-immune|{foe}", "|-fail|")):
            return "막힘"
        if l.startswith(f"|-supereffective|{foe}"):
            return "약점"
        if l.startswith("|-miss|"):
            return "빗나감"
    return "보통"


def action(event):
    _, kind, who, *rest = event.split("|")
    if kind == "switch":
        return "교체"
    if kind == "move":
        move = MOVES.get(re.sub("[^a-z0-9]", "", rest[0].lower()))
        return "교체" if rest[0] in PIVOT else "모름" if move is None else "변화기" if move["category"] == "Status" else "공격"
    return {"faint": "먼저 쓰러짐"}.get(kind, "모름")


def build():
    df, sample, _, _ = load_rows(6000)
    logs = sample.set_index("id").log
    info, hp = {}, {}
    for g in df.game.unique():
        log = logs[g]
        p = {s: re.search(rf"(?m)^\|player\|p{s}\|([^|\n]+)\|[^|\n]*\|(\d+)", log) for s in (1, 2)}
        if not all(p.values()):
            continue
        winner = re.search(r"(?m)^\|win\|(.+)$", log)[1].strip()
        assert winner in (p[1][1].strip(), p[2][1].strip()), g
        info[g] = (1 if winner == p[1][1].strip() else 2, int(p[1][2]) - int(p[2][2]))
        hp[g] = team_hp(log)
    df = df[df.game.isin(info)]
    cols = ["game", "turn", "side", "y", "event", *STATE, "bench_seen", "bench_safe", "bench_hits"]
    op = df[cols].assign(me=3 - df.side).drop(columns="side")
    m = df[cols].rename(columns={"side": "me"}).merge(op, on=["game", "turn", "me"], suffixes=("_me", "_op"))
    m["win"] = [int(info[g][0] == s) for g, s in zip(m.game, m.me)]
    m["rating_diff"] = [info[g][1] * (1 if s == 1 else -1) for g, s in zip(m.game, m.me)]
    m["rating_min"] = [min(int(x) for x in re.findall(r"(?m)^\|player\|p[12]\|[^|\n]+\|[^|\n]*\|(\d+)", logs[g])[:2]) for g in m.game]
    m["team_me"] = [hp[g][t][s - 1] for g, t, s in zip(m.game, m.turn, m.me)]
    m["team_op"] = [hp[g][t][2 - s] for g, t, s in zip(m.game, m.turn, m.me)]
    m["act"] = m.event_me.map(action)
    # 상대의 선택: 바로 교체 / 남음. 유턴류는 나가는 시점이 달라 이 비교에서는 뺀다.
    m["op_switch"] = np.where(m.y_op.eq(0), 0, np.where(m.event_op.str.startswith("|switch"), 1, -1))
    m["hit"] = [result(logs[g].split(f"|turn|{t}\n")[1].split("|turn|")[0], s) if o == 1 and a == "공격" else ""
                for g, t, s, o, a in zip(m.game, m.turn, m.me, m.op_switch, m.act)]
    return m


def adjusted(d, group, control=CONTROL):
    """같은 상황에서 집단만 바꿨을 때의 평균 예측 승률 {집단: 승률}."""
    names = sorted(d[group].unique())
    X = lambda g: np.column_stack([d[control].values, *((g == n).astype(float) for n in names[1:])])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=1000)).fit(X(d[group].values), d.win)
    return {n: model.predict_proba(X(np.full(len(d), n, object)))[:, 1].mean() for n in names}


def boot(d, stat):
    """경기 단위 복원추출 95% 신뢰구간."""
    rows = list(d.reset_index(drop=True).groupby("game").indices.values())
    rng = np.random.default_rng(SEED)
    s = pd.DataFrame([stat(d.iloc[np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])]) for _ in range(BOOT)])
    return pd.DataFrame({"추정": pd.Series(stat(d)), "하한": s.quantile(.025), "상한": s.quantile(.975)})


def main():
    m = build()
    print(f"양쪽 모두 교체할 수 있었던 선택 {len(m)}개, {m.game.nunique()}경기 (레이팅 있는 경기만)")
    print(m.groupby("op_switch").act.value_counts().unstack(0).to_string())

    print("\n## 1. 상대가 바로 교체한 턴: 내 행동의 결과별 승률")
    s = m[m.op_switch.eq(1) & ~m.act.isin(["모름", "먼저 쓰러짐"])].copy()
    s["group"] = np.where(s.act.eq("공격"), "공격-" + s.hit, s.act)
    raw = s.groupby("group").agg(턴=("win", "size"), 승률=("win", "mean"), 레이팅차=("rating_diff", "mean"),
                                 내HP합=("team_me", "mean"), 상대HP합=("team_op", "mean"))
    raw["보정 승률"] = pd.Series(adjusted(s, "group"))
    print(raw.round(3).to_string())

    def gaps(d):
        a = adjusted(d, "group")
        return {f"{n} - 공격-막힘": 100 * (a[n] - a["공격-막힘"]) for n in a if n != "공격-막힘"}
    print("보정한 승률 차이(%p)\n" + boot(s, gaps).round(3).to_string())
    s["two"] = np.where(s.group.eq("공격-막힘"), "막힘", "그 밖")

    def two(d):
        a = adjusted(d, "two")
        return {"보정": 100 * (a["그 밖"] - a["막힘"]), "보정 전": 100 * (d.win[d.two.eq("그 밖")].mean() - d.win[d.two.eq("막힘")].mean())}
    print("막히지 않음 - 막힘(%p)\n" + boot(s, two).round(3).to_string())

    print("\n막히지 않음 - 막힘(%p), 조건을 바꾼 점검")
    first = s.sample(frac=1, random_state=SEED).drop_duplicates("game")
    for label, d, c in (("공개된 벤치 정보도 보정", s, CONTROL + EXTRA), ("경기마다 한 턴만", first, CONTROL),
                        ("두 사람 모두 레이팅 중앙값 이상", s[s.rating_min.ge(s.rating_min.median())], CONTROL),
                        ("공격한 턴끼리만", s[s.act.eq("공격")], CONTROL), ("1~3턴", s[s.turn.le(3)], CONTROL),
                        ("4턴 이후", s[s.turn.ge(4)], CONTROL)):
        f = lambda d: (lambda a: {label: 100 * (a["그 밖"] - a["막힘"])})(adjusted(d, "two", c))
        print(boot(d, f).round(3).to_string(header=False), f"({len(d)}턴)")

    print("\n## 2. 공격과 다른 행동의 승률 차이로 구한 손해 배수")
    for label, faint in (("먼저 쓰러진 턴은 공격으로 셈", True), ("먼저 쓰러진 턴은 뺌", False)):
        d = m[m.op_switch.ge(0) & m.act.isin(["공격", "변화기", "교체"] + ["먼저 쓰러짐"] * faint)].copy()
        d["pair"] = np.where(d.act.isin(["공격", "먼저 쓰러짐"]), "공격", "대비") + np.where(d.op_switch.eq(1), "/교체", "/남음")

        def costs(d):
            fn = (lambda a: 100 * (a["대비/교체"] - a["공격/교체"]))(adjusted(d[d.op_switch.eq(1)], "pair"))
            fp = (lambda a: 100 * (a["공격/남음"] - a["대비/남음"]))(adjusted(d[d.op_switch.eq(0)], "pair"))
            return {"놓친 손해 FN": fn, "헛된 대비 손해 FP": fp, "배수 FN/FP": fn / fp}
        print(label, d.pair.value_counts().to_dict())
        print(boot(d, costs).round(3).to_string())


if __name__ == "__main__":
    with open(BASE / "report/승률 비교.txt", "w") as f, redirect_stdout(f):
        main()
