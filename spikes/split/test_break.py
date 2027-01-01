import unittest


class DeliberateBreak(unittest.TestCase):
    def test_deliberate_break(self):
        self.fail("Shows that CI turns red. Removed in the next commit.")
