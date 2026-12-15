"""The P0 audit on the synthetic build: every planted condition is found, with the exact count.
tests/synthetic.py describes what each game plants."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from scripts.p0.audit import audit, render
from scripts.p0.build import build
from tests.synthetic import N_PLAYERS, make_db


class AuditFindsPlantedConditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = Path(cls._tmp.name)
        with contextlib.redirect_stdout(io.StringIO()):
            build(make_db(d / "d.sqlite"), d / "arrays")
            cls.r = audit(d / "arrays")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def hard(self, name):
        return next(h for h in self.r["hard"] if h["check"] == name)

    def test_hard_checks_compare_with_the_feasibility_counts(self):
        self.assertEqual(self.hard("games")["value"], 5)
        self.assertFalse(self.hard("games")["ok"], "5 synthetic games are not the real 11.6M")
        self.assertEqual(self.hard("games of at least 15 minutes")["value"], 4, "900 s counts, 899 s does not")
        self.assertEqual(self.hard("games per patch")["value"], {"16.9": 1, "16.19": 3, "16.20": 1})

    def test_an_emerald_game_before_the_merge_rowid_breaks_the_boundary(self):
        self.assertEqual(self.hard("rows breaking the merge boundary")["value"], 1)

    def test_soft_checks_count_each_planted_case(self):
        soft = self.r["soft"]
        self.assertEqual(soft["created_before_since"], 1)
        self.assertEqual(soft["earliest_minutes_before_since"], round(1000 / 60, 1))
        self.assertEqual(soft["ended_after_stored"], 1)
        self.assertEqual(soft["rank_count_out_of_range"], 1, "8 Diamond+ and 3 Emerald players is 11")
        self.assertEqual(soft["crawled_players_not_in_roster"], 1, "puuid 99 is in the EUW1 roster, crawled on KR")
        self.assertEqual(soft["roster_players_on_two_platforms"], 1)
        self.assertEqual(soft["platforms_with_two_regions"], 0)

    def test_player_counts(self):
        players = self.r["profile"]["players"]
        self.assertEqual(players["total"], N_PLAYERS)
        self.assertEqual(players["crawled_with_games"], 2)
        self.assertEqual(players["only_in_emerald_crawled_games"], 10)

    def test_coverage_counts(self):
        cov = self.r["coverage"]
        self.assertEqual(cov["crawled_players"], 3)
        self.assertEqual(cov["crawled_players_without_window"], 1)
        self.assertEqual(cov["last_crawl_over_7_days_before_final_refresh"], 1, "EUW1: 8 days")
        self.assertEqual(cov["last_crawl_over_2_days_before_final_refresh"], 1, "KR: under a day")
        self.assertEqual(cov["off_ladder_at_final_refresh"], 1, "puuid 1 was last seen before the KR refresh")
        self.assertEqual((cov["crawled_appearances_inside_window"], cov["crawled_appearances_after_window"]), (3, 1))

    def test_the_report_renders(self):
        md = render(self.r)
        self.assertIn("## Hard checks", md)
        self.assertIn("| games | 5 | 11,615,690 | NO |", md)


if __name__ == "__main__":
    unittest.main()
