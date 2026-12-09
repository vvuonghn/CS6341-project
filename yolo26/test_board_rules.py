import unittest

from board_rules import label_char, new_o, status, vote, winner


class BoardRules(unittest.TestCase):
    def test_labels(self):
        self.assertEqual([label_char(n) for n in "012"], [".", "O", "X"])

    def test_turns(self):
        self.assertEqual(status("." * 9)[0], "robot")
        self.assertEqual(status("X........")[0], "human")
        self.assertEqual(status("X...O....")[0], "robot")
        self.assertEqual(status("XX.......")[0], "bad")

    def test_over(self):
        self.assertEqual(winner("XXXOO...."), "X")
        self.assertEqual(status("XXXOO....")[0], "over")
        self.assertEqual(winner("XOXXOOOXX"), "draw")

    def test_vote_ignores_one_bad_frame(self):
        good, bad = "X...O....", "X.......O"
        self.assertEqual(vote([good, good, bad, good, good]), good)

    def test_new_o(self):
        self.assertEqual(new_o("X........", "X...O....")[0], 4)
        self.assertIsNone(new_o("X........", "X........")[0])
        self.assertIsNone(new_o("X........", "X...OO...")[0])
        self.assertIsNone(new_o("X........", "....O....")[0])  # old X vanished
        self.assertIsNone(new_o("X........", "X...X....")[0])  # new mark is not O


if __name__ == "__main__":
    unittest.main()
