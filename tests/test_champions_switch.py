import unittest

import pandas as pd

from codes.champions_switch import COLUMNS, FEATURES, STATS, parse


START = (
    "|switch|p1a: Garchomp|Garchomp, L50|100/100\n"
    "|switch|p2a: Primarina|Primarina, L50|100/100\n"
)
END = (
    "|turn|2\n"
    "|move|p1a: Garchomp|Tackle|p2a: Primarina\n"
    "|move|p2a: Primarina|Tackle|p1a: Garchomp\n"
)


def rows(events=""):
    columns = ["game", "turn", "side", "species", "opponent", *COLUMNS, "y", "event"]
    return pd.DataFrame(parse("test-game", START + events + END), columns=columns)


class PivotLabelTest(unittest.TestCase):
    def test_pivot_move_counts_as_switch(self):
        end = "|turn|2\n|move|p1a: Garchomp|U-turn|p2a: Primarina\n|move|p2a: Primarina|Tackle|p1a: Garchomp\n"
        frame = pd.DataFrame(parse("test-game", START + end),
                             columns=["game", "turn", "side", "species", "opponent", *COLUMNS, "y", "event"])
        self.assertEqual(frame.set_index("side").y.to_dict(), {1: 1, 2: 0})


class StatFeaturesTest(unittest.TestCase):
    def test_opposite_changes_do_not_cancel(self):
        baseline = rows().iloc[0]
        changed = rows(
            "|-boost|p1a: Garchomp|atk|2\n"
            "|-unboost|p1a: Garchomp|def|2\n"
        ).iloc[0]
        self.assertEqual((changed.atk, changed["def"]), (2, -2))
        self.assertFalse(changed[FEATURES].equals(baseline[FEATURES]))
        self.assertTrue(changed[["disadvantage", "advantage", "bench", "hp", "y"]].equals(
            baseline[["disadvantage", "advantage", "bench", "hp", "y"]]))
        self.assertEqual(len(FEATURES), 15)
        self.assertNotIn("boost", FEATURES)

    def test_each_stat_is_preserved_and_missing_stats_are_zero(self):
        self.assertTrue(rows()[STATS].eq(0).all().all())
        events = "".join(f"|-setboost|p1a: Garchomp|{stat}|{value}\n"
                         for stat, value in zip(STATS, range(-3, 4)))
        frame = rows(events)
        self.assertEqual(frame.iloc[0][STATS].tolist(), list(range(-3, 4)))
        self.assertTrue(frame.iloc[1][STATS].eq(0).all())

    def test_each_stat_is_clamped_independently(self):
        frame = rows("|-boost|p1a: Garchomp|atk|5\n"
                     "|-boost|p1a: Garchomp|atk|5\n"
                     "|-unboost|p1a: Garchomp|def|5\n"
                     "|-unboost|p1a: Garchomp|def|5\n")
        self.assertEqual((frame.iloc[0].atk, frame.iloc[0]["def"]), (6, -6))

    def test_resets_preserve_existing_behavior(self):
        events = "|-boost|p1a: Garchomp|atk|2\n|-unboost|p1a: Garchomp|def|2\n"
        negative_cleared = rows(events + "|-clearnegativeboost|p1a: Garchomp\n").iloc[0]
        self.assertEqual((negative_cleared.atk, negative_cleared["def"]), (2, 0))
        for reset in ("|-clearboost|p1a: Garchomp\n", "|-clearallboost\n",
                      "|switch|p1a: Garchomp|Garchomp, L50|100/100\n"):
            with self.subTest(reset=reset):
                self.assertTrue(rows(events + reset)[STATS].eq(0).all().all())


class FacingFeaturesTest(unittest.TestCase):
    def test_foe_boosts_and_speed_order(self):
        # Garchomp base Speed 102, Primarina 60; +2 makes Primarina 120.
        plain = rows().set_index("side")
        self.assertEqual(plain.faster.to_dict(), {1: 1.0, 2: 0.0})
        boosted = rows("|-boost|p2a: Primarina|spe|2\n|-boost|p1a: Garchomp|atk|1\n").set_index("side")
        self.assertEqual(boosted.faster.to_dict(), {1: 0.0, 2: 1.0})
        self.assertEqual((boosted.loc[2, "foe_atk"], boosted.loc[1, "foe_spe"], boosted.loc[1, "foe_atk"]), (1, 2, 0))
        self.assertEqual(len(FEATURES), 15)


class BenchFeaturesTest(unittest.TestCase):
    def test_only_revealed_living_bench_counts(self):
        self.assertTrue(rows()[["bench_seen", "bench_safe", "bench_hits"]].eq(0).all().all())
        # p2 reveals Weavile (dark/ice): Garchomp (ground/dragon) does not hit it super effectively, ice hits Garchomp.
        swap = ("|turn|1\n|switch|p2a: Weavile|Weavile, L50|100/100\n"
                "|move|p1a: Garchomp|Tackle|p2a: Weavile\n"
                "|switch|p2a: Primarina|Primarina, L50|100/100\n")
        frame = rows(swap)
        p2 = frame[frame.side.eq(2) & frame.turn.eq(2)].iloc[0]
        self.assertEqual((p2.bench_seen, p2.bench_safe, p2.bench_hits), (1, 1, 1))
        fainted = rows(swap.replace("|switch|p2a: Primarina", "|faint|p2a: Weavile\n|switch|p2a: Primarina"))
        self.assertEqual(fainted[fainted.side.eq(2) & fainted.turn.eq(2)].bench_seen.tolist(), [0])

class FlowFeaturesTest(unittest.TestCase):
    def test_switch_history_and_turns_in(self):
        swap = ("|turn|1\n|switch|p2a: Weavile|Weavile, L50|100/100\n"
                "|move|p1a: Garchomp|Tackle|p2a: Weavile\n")
        frame = rows(swap).set_index(["turn", "side"])
        first = frame.loc[(1, 2), ["prev_switches", "last_switch", "turns_in"]].tolist()
        self.assertEqual(first, [0, 0, 1])
        self.assertEqual(frame.loc[(2, 2), ["prev_switches", "last_switch", "turns_in"]].tolist(), [1, 1, 1])
        self.assertEqual(frame.loc[(2, 1), ["prev_switches", "last_switch", "turns_in"]].tolist(), [0, 0, 2])
        self.assertEqual(frame.loc[(1, 2), "y"], 1)
        self.assertEqual(frame.loc[(2, 1), ["turns_2", "turns_3", "turns_4p"]].tolist(), [1, 0, 0])
        self.assertEqual(frame.loc[(2, 2), ["turns_2", "turns_3", "turns_4p"]].tolist(), [0, 0, 0])


class FieldFeaturesTest(unittest.TestCase):
    COLS = ["rocks", "hazard_other", "toxic", "status_other", "foe_move_threat", "own_move_threat"]

    def test_hazards_status_and_revealed_moves(self):
        # Moonblast (fairy) hits Garchomp; Dragon Claw does nothing to fairy Primarina.
        frame = rows("|-sidestart|p2: Bob|move: Stealth Rock\n|-status|p2a: Primarina|tox\n"
                     "|move|p1a: Garchomp|Dragon Claw|p2a: Primarina\n"
                     "|move|p2a: Primarina|Moonblast|p1a: Garchomp\n").set_index("side")
        self.assertEqual(frame.loc[2, self.COLS].tolist(), [1, 0, 1, 0, 0, 1])
        self.assertEqual(frame.loc[1, self.COLS].tolist(), [0, 0, 0, 0, 1, 0])

    def test_removal_and_status_from_switch_line(self):
        frame = rows("|-sidestart|p2: Bob|move: Stealth Rock\n|-sidestart|p2: Bob|Spikes\n"
                     "|-sideend|p2: Bob|Stealth Rock|[from] move: Defog\n"
                     "|switch|p2a: Primarina|Primarina, L50|50/100 par\n").set_index("side")
        self.assertEqual(frame.loc[2, self.COLS].tolist(), [0, 1, 0, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
