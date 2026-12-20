"""Tests for tools/hbm_estimate.py's room rules and RFC 0010's .par slot regression (issue #32).

Run: python3 -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import hbm_estimate  # noqa: E402

ULTRA = hbm_estimate.frame_from_config(json.loads((ROOT / "configs" / "nemotron-3-ultra.json").read_text()))

# RFC 0010 §4's two drafts, as written there.
ULTRA_BF16_PAR = """protocol UltraBf16 {
  commitment = Commitment(field = prime128_binary128, code = reed_solomon, hash = blake2b, security = 128, proofs = 17000)
  work = 23
  batching = whole
  keys = [Key(length = 1024, slots = 112)]
  shown = [batch_count, places, lengths, renewals]
}
"""
ULTRA_BF16_8K_PAR = """protocol UltraBf168K {
  commitment = Commitment(field = prime128_binary128, code = reed_solomon, hash = blake2b, security = 128, proofs = 17000)
  work = 23
  batching = whole
  keys = [Key(name = "to1K", length = 1024, slots = 112),
          Key(name = "to2K", length = 2048, slots = 56),
          Key(name = "to4K", length = 4096, slots = 24),
          Key(name = "to8K", length = 8192, slots = 8)]
  shown = [batch_count, places, lengths, renewals]
}
"""


def slots(room):
    return [hbm_estimate.most_slots(ULTRA, n, room) for n in hbm_estimate.LENGTHS]


class RoomRules(unittest.TestCase):
    def test_rooms(self):
        self.assertAlmostEqual(hbm_estimate.room_of(141, "proportional") / 1e9, 155.1, places=1)
        self.assertAlmostEqual(hbm_estimate.room_of(141, "additive") / 1e9, 153.3, places=1)
        # With CARD = upstream's H100 both rules give upstream's ROOM.
        self.assertEqual(hbm_estimate.room_of(80, "additive"), hbm_estimate.ROOM_H100)
        self.assertEqual(hbm_estimate.room_of(80, "proportional"), hbm_estimate.ROOM_H100)
        self.assertAlmostEqual(hbm_estimate.room_of(141, "additive", card=151.2e9) / 1e9, 154.3, places=1)
        with self.assertRaises(ValueError):
            hbm_estimate.room_of(192, "additive")

    def test_h200_additive_is_14_7_3_1(self):
        self.assertEqual(slots(hbm_estimate.room_of(141, "additive")), [14, 7, 3, 1])

    def test_h200_proportional_is_15_7_3_1(self):
        self.assertEqual(slots(hbm_estimate.room_of(141, "proportional")), [15, 7, 3, 1])

    def test_rfc0009_needs_at_1k(self):
        # RFC 0009 §2: 127.4/136.3/145.1/154.0/162.8 GB for 12-16 slots a card at 1K.
        for n_slots, gb in zip(range(12, 17), (127.4, 136.3, 145.1, 154.0, 162.8)):
            self.assertAlmostEqual(hbm_estimate.need(ULTRA, n_slots, 1024) / 1e9, gb, delta=0.1, msg=n_slots)

    def test_rfc0009_other_lengths(self):
        # RFC 0009 §2's table at 2K/4K/8K: the planned slot's need and the next slot's.
        for n, k, gb, nxt in ((2048, 7, 145.1, 162.8), (4096, 3, 140.8, 180.7), (8192, 1, 119.1, 220.8)):
            self.assertAlmostEqual(hbm_estimate.need(ULTRA, k, n) / 1e9, gb, delta=0.1)
            self.assertAlmostEqual(hbm_estimate.need(ULTRA, k + 1, n) / 1e9, nxt, delta=0.1)

    def test_cli_default_unchanged_and_additive(self):
        tool = [sys.executable, str(ROOT / "tools" / "hbm_estimate.py"), str(ROOT / "configs" / "nemotron-3-ultra.json")]
        out = subprocess.run(tool, capture_output=True, text=True, check=True).stdout
        self.assertIn("   141    155.1     15      7      3      1", out)
        self.assertNotIn("room rule", out)
        out = subprocess.run(tool + ["--room-rule", "additive"], capture_output=True, text=True, check=True).stdout
        self.assertIn("   141    153.3     14      7      3      1", out)
        bad = subprocess.run(tool + ["--room-rule", "additive", "--hbm", "192"], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("give --card-bytes", bad.stderr)
        out = subprocess.run(tool + ["--room-rule", "additive", "--hbm", "192", "--card-bytes", "203e9", "--json"],
                             capture_output=True, text=True, check=True).stdout
        row = json.loads(out)["rows"][0]
        self.assertEqual((row["room_rule"], row["card_bytes"]), ("additive", 203e9))


class ParSlots(unittest.TestCase):
    def test_rfc0010_drafts_pass(self):
        one = hbm_estimate.check_par_slots(ULTRA_BF16_PAR)
        self.assertEqual([(k["length"], k["slots"]) for k in one], [(1024, 112)])
        eight = hbm_estimate.check_par_slots(ULTRA_BF16_8K_PAR, hbm=141)
        self.assertEqual([k["slots"] for k in eight], [112, 56, 24, 8])
        self.assertEqual([k["name"] for k in eight], ["to1K", "to2K", "to4K", "to8K"])
        self.assertEqual([k["proportional_bound"] for k in eight], [15, 7, 3, 1])
        self.assertEqual([k["additive_plan"] for k in eight], [14, 7, 3, 1])

    def test_stretch_key_fails_the_plan(self):
        # 120 requests (15 a card) is under the proportional bound but not the additive plan:
        # RFC 0009 adopts it only after M-2, which also moves CARD or this check.
        with self.assertRaisesRegex(AssertionError, "additive plan 14"):
            hbm_estimate.check_par_slots(ULTRA_BF16_PAR.replace("slots = 112", "slots = 120"))

    def test_refusals(self):
        with self.assertRaisesRegex(AssertionError, "not a multiple of 8"):
            hbm_estimate.check_par_slots(ULTRA_BF16_PAR.replace("slots = 112", "slots = 113"))
        with self.assertRaisesRegex(AssertionError, "proportional bound"):
            hbm_estimate.check_par_slots(ULTRA_BF16_PAR.replace("slots = 112", "slots = 128"))
        with self.assertRaisesRegex(AssertionError, "to8K.*proportional bound 1"):
            hbm_estimate.check_par_slots(ULTRA_BF16_8K_PAR.replace("slots = 8)", "slots = 16)"))
        with self.assertRaisesRegex(AssertionError, "no Key"):
            hbm_estimate.check_par_slots("protocol X {}")
        with self.assertRaises(ValueError):
            hbm_estimate.check_par_slots("keys = [Key(length = 1024)]")

    def test_card_moves_the_plan(self):
        # A measured CARD 1.5 GB larger than the estimate admits the 15th slot (154.0 GB need).
        hbm_estimate.check_par_slots(ULTRA_BF16_PAR.replace("slots = 112", "slots = 120"), card=151.7e9)


if __name__ == "__main__":
    unittest.main()
