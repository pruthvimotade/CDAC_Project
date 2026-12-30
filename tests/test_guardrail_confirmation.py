"""Regression checks for the additional guardrail passes."""
from collections import deque
from unittest import TestCase

import torch

from src.detector import GuardrailVideoTracker


class GuardrailConfirmationTest(TestCase):
    def setUp(self):
        self.tracker = GuardrailVideoTracker.__new__(GuardrailVideoTracker)
        self.tracker.history = deque(maxlen=2)
        self.left = torch.tensor([0, 20, 60, 55, .22, 1])
        self.right = torch.tensor([[90, 20, 155, 55, .75, 1]])
        self.empty = torch.empty((0, 6))

    def test_extra_views_cannot_confirm_each_other_in_one_frame(self):
        first = self.tracker._confirm(self.right, [self.left, self.left])
        self.assertTrue(torch.equal(first, self.right))
        second = self.tracker._confirm(self.right, [self.left])
        self.assertTrue(torch.equal(second, torch.cat([self.right, self.left[None]])))

    def test_confirmation_expires_and_existing_box_wins(self):
        self.tracker._confirm(self.empty, [self.left])
        for _ in range(2):
            self.tracker._confirm(self.empty, [])
        self.assertEqual(len(self.tracker._confirm(self.empty, [self.left])), 0)
        self.assertTrue(torch.equal(self.tracker._confirm(self.left[None], [self.left]), self.left[None]))

    def test_weak_left_box_requires_three_frames(self):
        weak = self.left.clone()
        weak[4] = .16
        for _ in range(2):
            self.assertFalse(len(self.tracker._confirm(self.empty, [weak])))
        self.assertEqual(len(self.tracker._confirm(self.empty, [weak])), 1)
