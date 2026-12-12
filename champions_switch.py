"""Run from the project directory with pandas, pyarrow and scikit-learn."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
DEX = BASE / "data/champions/dex"
SPECIES = json.loads((DEX / "showdown_pokedex.json").read_text())
MOVES = json.loads((DEX / "showdown_moves.json").read_text())
CHART = {f.stem: json.loads(f.read_text())["damage_relations"]
         for f in (DEX / "pokeapi_types").glob("*.json")}
STATS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
FOE_STATS = ["foe_atk", "foe_spa", "foe_spe"]
# Bench variables use only bench Pokemon already revealed in this game, as the opponent would see them.
BENCH = ["bench_seen", "bench_safe", "bench_hits"]
# Game flow so far: earlier switch decisions by this player and turns the current Pokemon has been in.
FLOW = ["prev_switches", "last_switch", "turns_in"]
# One-hot turns_in (1 is the reference): the switch rate rises then falls, which a line cannot follow.
TURNS = ["turns_2", "turns_3", "turns_4p"]
# Field state: hazards on this player's side, this Pokemon's status, and moves already used this game.
HAZARDS = {"Stealth Rock", "Spikes", "Toxic Spikes", "Sticky Web"}
FIELD = ["rocks", "hazard_other", "toxic", "status_other", "foe_move_threat", "own_move_threat"]
COLUMNS = ["disadvantage", "advantage", *STATS, "bench", "hp", *FOE_STATS, "faster", *BENCH, *FLOW, *TURNS, *FIELD]  # what parse() yields
# Chosen with compare_features.py on the first 3,000 games only (repeated splits, test never used).
# Accuracy/evasion barely change (under 0.3% of rows), so two bench variables took their place.
# The other columns stay as candidates that did not pass the adoption rule.
FEATURES = ["disadvantage", "advantage", "atk", "def", "spa", "spd", "spe", "bench", "hp", "bench_safe", "bench_hits",
            "prev_switches", *TURNS]
SEED = 42
# Moves that leave the field after acting; choosing one is a decision to switch out.
PIVOT = {"U-turn", "Volt Switch", "Flip Turn", "Parting Shot", "Teleport", "Chilly Reception", "Shed Tail"}


def types(name):
    entry = SPECIES.get(re.sub("[^a-z0-9]", "", name.lower()), {})
    return tuple(t.lower() for t in entry.get("types", []))


@lru_cache(None)
def threatens(attacker, defender):
    for t in attacker:
        chart = CHART[t]
        multiplier = 1
        for d in defender:
            if d in chart["no_damage_to"]:
                multiplier = 0
            elif d in chart["half_damage_to"]:
                multiplier *= 0.5
            elif d in chart["double_damage_to"]:
                multiplier *= 2
        if multiplier > 1:
            return 1
    return 0


def speed(mon):
    # shortcut: base Speed x stage only; ignores EVs, nature, Scarf, paralysis, Tailwind and Trick Room.
    entry = SPECIES.get(re.sub("[^a-z0-9]", "", mon["name"].lower()), {})
    stage = mon["stats"].get("spe", 0)
    return entry.get("baseStats", {}).get("spe", np.nan) * max(2, 2+stage) / max(2, 2-stage)


def faster(mon, other):
    mine, theirs = speed(mon), speed(other)
    return np.nan if np.isnan(mine) or np.isnan(theirs) else 0.5 if mine == theirs else float(mine > theirs)


def bench_info(seen, mon, other):
    known = [m for m in seen.values() if m is not mon and m["hp"] > 0 and m["types"]
             and all(t in CHART for t in m["types"])]
    return (len(known),
            int(any(not threatens(other["types"], m["types"]) for m in known)),
            int(any(threatens(m["types"], other["types"]) for m in known)))


def move_threat(mon, target):
    """1 if a damaging move this Pokemon has already used hits the target super effectively."""
    kinds = {(MOVES[m]["type"].lower(),) for m in mon.get("moves", ()) if MOVES[m]["category"] != "Status"}
    return int(any(k[0] in CHART and threatens(k, target["types"]) for k in kinds))


def hp_pct(condition):
    fraction = condition.split()[0]
    if "/" not in fraction:
        return 0 if fraction == "0" else np.nan
    value, total = map(int, fraction.rstrip("gyr").split("/"))
    return 100 * value / total


def parse(game, log):
    active = [{}, {}]
    seen = [{}, {}]  # nickname -> last state of each Pokemon that has appeared
    bench = [2, 2]
    switches, last = [0, 0], [0, 0]  # per player: earlier decisions labelled 1, and the latest label
    hazards = [set(), set()]
    pending = {}
    turn = 0
    move_phase = False
    for line in log.splitlines():
        parts = line.split("|")
        if len(parts) < 2:
            continue
        event, *a = parts[1:]
        if event == "turn":
            turn = int(a[0])
            pending = {}
            move_phase = False
            for i, mon in enumerate(active):
                other = active[1-i]
                mon["turns"] = mon.get("turns", 0) + 1
                if (bench[i] > 0 and mon.get("types") and other.get("types")
                        and all(t in CHART for t in mon["types"] + other["types"])
                        and mon["hp"] > 0 and other["hp"] > 0 and not mon["locked"]):
                    pending[i] = (game, turn, i+1, mon["name"], other["name"],
                                  threatens(other["types"], mon["types"]),
                                  threatens(mon["types"], other["types"]),
                                  *(mon["stats"].get(stat, 0) for stat in STATS),
                                  bench[i], mon["hp"],
                                  *(other["stats"].get(stat, 0) for stat in ("atk", "spa", "spe")),
                                  faster(mon, other), *bench_info(seen[i], mon, other),
                                  switches[i], last[i], mon["turns"],
                                  int(mon["turns"] == 2), int(mon["turns"] == 3), int(mon["turns"] >= 4),
                                  int("Stealth Rock" in hazards[i]), int(bool(hazards[i] - {"Stealth Rock"})),
                                  int(mon["status"] == "tox"), int(mon["status"] not in ("", "tox")),
                                  move_threat(other, mon), move_threat(mon, other))
            continue
        if event == "upkeep":
            pending.clear()
        if event == "-clearallboost":
            for mon in active:
                mon["stats"].clear()
        if event in ("-sidestart", "-sideend") and a[1].removeprefix("move: ") in HAZARDS:
            side = hazards[int(a[0][1])-1]
            (side.add if event == "-sidestart" else side.discard)(a[1].removeprefix("move: "))
        elif event == "-swapsideconditions":
            hazards.reverse()
        if not a or not re.match(r"p[12]a:", a[0]):
            continue
        i = int(a[0][1])-1
        mon = active[i]
        if event in ("move", "cant"):
            move_phase = True
        # A faint or drag after a move also reveals that this player stayed in.
        if i in pending:
            y = None
            if event == "switch":
                row = pending.pop(i)
                if not move_phase and len(a) == 3 and mon["hp"] > 0:
                    y = 1
            elif event in ("move", "cant") or (move_phase and event in ("faint", "drag")):
                row, y = pending.pop(i), int(event == "move" and a[1] in PIVOT)
            if y is not None:
                switches[i] += y
                last[i] = y
                yield (*row, y, line)
        if event in ("switch", "drag"):
            name = a[1].split(",")[0]
            old = seen[i].get(a[0][5:], {})
            active[i] = seen[i][a[0][5:]] = dict(name=name, types=types(name), hp=hp_pct(a[2]),
                                                  stats={}, locked=False, moves=old.get("moves", set()),
                                                  status=(a[2].split()[1:] or [""])[0])
        elif event == "faint":
            bench[i] -= 1
            mon["hp"] = 0
        elif event in ("detailschange", "-formechange"):
            mon["name"] = a[1].split(",")[0]
            mon["types"] = types(mon["name"])
        elif event == "-start" and a[1] == "typechange":
            mon["types"] = tuple(a[2].lower().split("/"))
        elif event == "-start" and a[1] == "typeadd":
            mon["types"] = tuple(dict.fromkeys((*mon["types"], a[2].lower())))
        elif event in ("-damage", "-heal", "-sethp"):
            mon["hp"] = hp_pct(a[1])
            if event == "-sethp" and len(a) >= 4 and re.match(r"p[12]a:", a[2]):
                active[int(a[2][1])-1]["hp"] = hp_pct(a[3])
        elif event in ("-boost", "-unboost", "-setboost"):
            stat, amount = a[1], int(a[2])
            if event == "-setboost":
                mon["stats"][stat] = amount
            else:
                delta = amount if event == "-boost" else -amount
                mon["stats"][stat] = np.clip(mon["stats"].get(stat, 0)+delta, -6, 6)
        elif event == "-clearnegativeboost":
            mon["stats"] = {k:v for k,v in mon["stats"].items() if v > 0}
        elif event == "-clearboost":
            mon["stats"].clear()
        elif event in ("-prepare", "-mustrecharge"):
            mon["locked"] = True
        elif event == "-status":
            mon["status"] = a[1]
        elif event == "-curestatus":
            mon["status"] = ""
        elif event == "-cureteam":
            for m in seen[i].values():
                m["status"] = ""
        elif event in ("move", "cant"):
            mon["locked"] = False
            move = re.sub("[^a-z0-9]", "", a[1].lower())
            if event == "move" and move in MOVES:
                mon["moves"].add(move)


def load_rows(n=6000):
    """Sample n eligible Reg M-A games and return (rows, sample, eligible, special).

    The sample order does not depend on n, so the first 3,000 games (used to choose variables) are
    always the same. Games are split 60/20/20 by sample position into train/val/test.
    """
    games = pd.read_parquet(BASE / "data/champions_singles/bss.parquet",
                            columns=["id", "formatid", "log"])
    games = games[games.formatid.eq("gen9championsbssregma")].drop_duplicates("id")
    eligible = games.log.str.count(r"\|poke\|p1\|").eq(6) & games.log.str.count(r"\|poke\|p2\|").eq(6)
    for marker in ("|teamsize|p1|3", "|teamsize|p2|3", "|teampreview|3"):
        eligible &= games.log.str.contains(marker+"\n", regex=False)
    sample = games[eligible].sort_values("id").sample(n, random_state=SEED)
    # Avoid carrying unreliable state across Illusion, Transform or Baton Pass.
    special = sample.log.str.contains(r"(?m)^\|(?:replace|-transform)\||^\|move\|[^|]*\|Baton Pass\|")
    rows = []
    for index, game in enumerate(sample.itertuples()):
        if special.iloc[index]:
            continue
        split = "train" if index < 0.6*n else "val" if index < 0.8*n else "test"
        rows.extend((*row, split) for row in parse(game.id, game.log))
    df = pd.DataFrame(rows, columns=["game","turn","side","species","opponent",*COLUMNS,"y","event","split"])
    assert not df.duplicated(["game","turn","side"]).any()
    assert df.hp.between(0,100).all() and df.bench.isin([1,2]).all()
    assert df[STATS].isin(range(-6, 7)).all().all()
    return df, sample, eligible, special


def main():
    df, sample, eligible, special = load_rows()
    print("Eligible, sampled, special:", eligible.sum(), len(sample), special.sum())
    print(df.groupby("split").agg(games=("game","nunique"), rows=("y","size"), switches=("y","sum")))
    train, val, test = [df[df.split.eq(s)] for s in ("train","val","test")]
    models = {"Logistic": make_pipeline(StandardScaler(), LogisticRegression())}
    trees = []
    for depth in (2,3,4,5):
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=50, random_state=SEED)
        tree.fit(train[FEATURES], train.y)
        trees.append((roc_auc_score(val.y, tree.predict_proba(val[FEATURES])[:,1]), depth, tree))
    _, depth, models["Tree"] = max(trees, key=lambda v:v[0])
    print("Tree depth:",depth)
    models["Logistic"].fit(train[FEATURES],train.y)
    predictions = {"Baseline": (np.full(len(val),train.y.mean()),np.full(len(test),train.y.mean()))}
    for name, model in models.items():
        predictions[name] = tuple(model.predict_proba(d[FEATURES])[:,1] for d in (val,test))
    for name, (v,t) in predictions.items():
        print(name, "AUC val/test",roc_auc_score(val.y,v),roc_auc_score(test.y,t))
        fpr,tpr,threshold = roc_curve(val.y,v,drop_intermediate=False)
        for cost in (1,2,3):
            loss = np.rint(fpr*(val.y==0).sum()) + cost*np.rint((1-tpr)*val.y.sum())
            cutoff = threshold[loss.argmin()]
            tn,fp,fn,tp = confusion_matrix(test.y,t>=cutoff,labels=[0,1]).ravel()
            print(cost,cutoff,tn,fp,fn,tp,100*(fp+cost*fn)/len(test))
    example = test[test.y.eq(1)].iloc[0]
    print(example.to_string())
    log = sample.set_index("id").loc[example.game,"log"]
    print(log.split(f"|turn|{example.turn}\n")[0].split("|turn|")[-1][-1500:])
    print(log.split(f"|turn|{example.turn}\n")[1][:450])


if __name__ == "__main__":
    main()
