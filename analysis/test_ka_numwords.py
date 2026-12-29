#!/usr/bin/env python3
"""Unit tests for analysis/ka_numwords.py (Georgian cardinal verbalizer).

Run:  python3 -m unittest analysis/test_ka_numwords.py   (from research/georgian-stt)
  or: python3 test_ka_numwords.py                        (from analysis/)

Expected forms are written by hand (standard Georgian vigesimal cardinals, citation form in -ი).
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ka_numwords as k  # noqa: E402

EXPECTED_0_100 = [
    "ნოლი", "ერთი", "ორი", "სამი", "ოთხი", "ხუთი", "ექვსი", "შვიდი", "რვა", "ცხრა",
    "ათი", "თერთმეტი", "თორმეტი", "ცამეტი", "თოთხმეტი", "თხუთმეტი", "თექვსმეტი", "ჩვიდმეტი", "თვრამეტი", "ცხრამეტი",
    "ოცი", "ოცდაერთი", "ოცდაორი", "ოცდასამი", "ოცდაოთხი", "ოცდახუთი", "ოცდაექვსი", "ოცდაშვიდი", "ოცდარვა", "ოცდაცხრა",
    "ოცდაათი", "ოცდათერთმეტი", "ოცდათორმეტი", "ოცდაცამეტი", "ოცდათოთხმეტი", "ოცდათხუთმეტი", "ოცდათექვსმეტი", "ოცდაჩვიდმეტი", "ოცდათვრამეტი", "ოცდაცხრამეტი",
    "ორმოცი", "ორმოცდაერთი", "ორმოცდაორი", "ორმოცდასამი", "ორმოცდაოთხი", "ორმოცდახუთი", "ორმოცდაექვსი", "ორმოცდაშვიდი", "ორმოცდარვა", "ორმოცდაცხრა",
    "ორმოცდაათი", "ორმოცდათერთმეტი", "ორმოცდათორმეტი", "ორმოცდაცამეტი", "ორმოცდათოთხმეტი", "ორმოცდათხუთმეტი", "ორმოცდათექვსმეტი", "ორმოცდაჩვიდმეტი", "ორმოცდათვრამეტი", "ორმოცდაცხრამეტი",
    "სამოცი", "სამოცდაერთი", "სამოცდაორი", "სამოცდასამი", "სამოცდაოთხი", "სამოცდახუთი", "სამოცდაექვსი", "სამოცდაშვიდი", "სამოცდარვა", "სამოცდაცხრა",
    "სამოცდაათი", "სამოცდათერთმეტი", "სამოცდათორმეტი", "სამოცდაცამეტი", "სამოცდათოთხმეტი", "სამოცდათხუთმეტი", "სამოცდათექვსმეტი", "სამოცდაჩვიდმეტი", "სამოცდათვრამეტი", "სამოცდაცხრამეტი",
    "ოთხმოცი", "ოთხმოცდაერთი", "ოთხმოცდაორი", "ოთხმოცდასამი", "ოთხმოცდაოთხი", "ოთხმოცდახუთი", "ოთხმოცდაექვსი", "ოთხმოცდაშვიდი", "ოთხმოცდარვა", "ოთხმოცდაცხრა",
    "ოთხმოცდაათი", "ოთხმოცდათერთმეტი", "ოთხმოცდათორმეტი", "ოთხმოცდაცამეტი", "ოთხმოცდათოთხმეტი", "ოთხმოცდათხუთმეტი", "ოთხმოცდათექვსმეტი", "ოთხმოცდაჩვიდმეტი", "ოთხმოცდათვრამეტი", "ოთხმოცდაცხრამეტი",
    "ასი",
]


class TestKaNumwords(unittest.TestCase):
    def test_0_to_100(self):
        self.assertEqual(len(EXPECTED_0_100), 101)
        for n, want in enumerate(EXPECTED_0_100):
            with self.subTest(n=n):
                self.assertEqual(k.cardinal(n), want)

    def test_bug_cases_have_da(self):
        # the exact regression: -და- dropped for 21-29, 41-49, 61-69, 81-89
        for n in list(range(21, 30)) + list(range(41, 50)) + list(range(61, 70)) + list(range(81, 90)):
            with self.subTest(n=n):
                self.assertIn("და", k.cardinal(n))
        self.assertEqual(k.cardinal(27), "ოცდაშვიდი")

    def test_hundreds(self):
        cases = {
            100: "ასი", 101: "ას ერთი", 111: "ას თერთმეტი", 121: "ას ოცდაერთი", 127: "ას ოცდაშვიდი",
            140: "ას ორმოცი", 145: "ას ორმოცდახუთი", 199: "ას ოთხმოცდაცხრამეტი",
            200: "ორასი", 221: "ორას ოცდაერთი", 300: "სამასი", 366: "სამას სამოცდაექვსი",
            400: "ოთხასი", 488: "ოთხას ოთხმოცდარვა", 500: "ხუთასი", 600: "ექვსასი",
            700: "შვიდასი", 800: "რვაასი", 802: "რვაას ორი", 900: "ცხრაასი", 999: "ცხრაას ოთხმოცდაცხრამეტი",
        }
        for n, want in cases.items():
            with self.subTest(n=n):
                self.assertEqual(k.cardinal(n), want)

    def test_thousands(self):
        cases = {
            1000: "ათასი", 1001: "ათას ერთი", 1021: "ათას ოცდაერთი", 1100: "ათას ასი",
            2000: "ორი ათასი", 6000: "ექვსი ათასი", 10000: "ათი ათასი",
            21000: "ოცდაერთი ათასი", 30000: "ოცდაათი ათასი", 45000: "ორმოცდახუთი ათასი",
            100000: "ასი ათასი", 121000: "ას ოცდაერთი ათასი", 330000: "სამას ოცდაათი ათასი",
            999999: "ცხრაას ოთხმოცდაცხრამეტი ათას ცხრაას ოთხმოცდაცხრამეტი",
            123456: "ას ოცდასამი ათას ოთხას ორმოცდათექვსმეტი",
        }
        for n, want in cases.items():
            with self.subTest(n=n):
                self.assertEqual(k.cardinal(n), want)

    def test_years(self):
        cases = {
            1900: "ათას ცხრაასი", 1918: "ათას ცხრაას თვრამეტი", 1921: "ათას ცხრაას ოცდაერთი",
            1940: "ათას ცხრაას ორმოცი", 1945: "ათას ცხრაას ორმოცდახუთი", 1966: "ათას ცხრაას სამოცდაექვსი",
            1988: "ათას ცხრაას ოთხმოცდარვა", 1999: "ათას ცხრაას ოთხმოცდაცხრამეტი",
            2000: "ორი ათასი", 2005: "ორი ათას ხუთი", 2007: "ორი ათას შვიდი", 2011: "ორი ათას თერთმეტი",
            2017: "ორი ათას ჩვიდმეტი", 2021: "ორი ათას ოცდაერთი", 2026: "ორი ათას ოცდაექვსი",
            2048: "ორი ათას ორმოცდარვა",
        }
        for n, want in cases.items():
            with self.subTest(n=n):
                self.assertEqual(k.cardinal(n), want)

    def test_every_value_contains_da_iff_needed(self):
        # structural check over 0..9999: a 20-block remainder in 1..19 always yields -და-
        for n in range(10000):
            w = k.cardinal(n)
            for part in (n % 100, (n // 1000) % 100 if n >= 1000 else 0):
                rem = part % 20
                if part >= 20 and 1 <= rem <= 19:
                    self.assertIn("და", w, msg=f"{n}: {w}")

    def test_matches_phase2_kit_verbalizer(self):
        kit = Path(__file__).resolve().parents[1] / "phase2_kit" / "scripts"
        if not (kit / "ka_numbers.py").exists():
            self.skipTest("phase2 kit not present")
        sys.path.insert(0, str(kit))
        import ka_numbers as kn  # noqa: E402
        diff = [n for n in range(0, 200000) if k.cardinal(n) != kn.cardinal(n)]
        self.assertEqual(diff[:10], [])


if __name__ == "__main__":
    unittest.main()
