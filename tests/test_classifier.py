"""Synthetic checks for the classification module and Eq. (1)."""

import unittest
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Classification tests require PyTorch.")

import torch
from torch import nn

from fpquant.classifier import FocalLoss, LegacyResNet, PatternClassifier, ResNet18


class FocalLossTests(unittest.TestCase):
    def test_equation_one(self):
        # Two observations of the minority class and one of the majority class.
        probs = np.array([[0.2, 0.8], [0.4, 0.6], [0.7, 0.3]])
        logits = torch.tensor(np.log(probs), requires_grad=True)
        targets = torch.tensor([0, 0, 1])
        loss = FocalLoss([10, 40])(logits, targets)
        p = np.array([0.2, 0.4, 0.3])
        alpha = np.array([2.5, 2.5, 0.625])
        expected = -np.mean(alpha * (1 - p) ** 2 * np.log(p))
        self.assertAlmostEqual(loss.item(), expected, places=12)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_extreme_logits(self):
        logits = torch.tensor([[1000.0, -1000.0], [1000.0, -1000.0]])
        loss = FocalLoss([2, 2])(logits, torch.tensor([0, 1]))
        self.assertEqual(loss.item(), 1000.0)

    def test_invalid_counts_and_targets(self):
        for counts in ([], [2, 0], [2.5, 1], [1, float("inf")]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                FocalLoss(counts)
        with self.assertRaises(ValueError):
            FocalLoss([1, 2])(torch.zeros(2, 3), torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            FocalLoss([1, 2])(torch.zeros(2, 2), torch.tensor([1]))


@unittest.skipUnless(find_spec("torchvision"), "ResNet-18 requires torchvision.")
class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_resnet18_layout_and_keys(self):
        from torchvision.models import resnet18

        net = ResNet18()
        self.assertEqual(net.net.conv1.weight.shape, (64, 1, 7, 7))
        self.assertEqual(net.net.conv1.stride, (2, 2))
        self.assertIsInstance(net.net.maxpool, nn.MaxPool2d)
        self.assertEqual(net.net.fc.weight.shape, (6, 512))
        self.assertIsNone(net.net.fc.bias)
        reference = resnet18()
        reference.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        reference.fc = nn.Linear(512, 6, bias=False)
        expected = {"net." + k: v.shape for k, v in reference.state_dict().items()}
        self.assertEqual({k: v.shape for k, v in net.state_dict().items()}, expected)

    def test_default_npz_inference(self):
        net = ResNet18().eval()
        image = np.arange(128 * 160, dtype=np.uint8).reshape(128, 160)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.npz"
            np.savez(path, **{k: v.numpy() for k, v in net.state_dict().items()})
            classifier = PatternClassifier(path)
        with torch.inference_mode():
            x = torch.from_numpy(image)[None, None].float() / 255
            expected = net(x)
            self.assertTrue(torch.equal(classifier.model(x), expected))
        self.assertEqual(classifier(image), expected.argmax().item() + 1)
        self.assertFalse(classifier.model.training)

    def test_legacy_requires_explicit_selection(self):
        state = LegacyResNet().state_dict()
        with patch("fpquant.classifier._load_weights", return_value=state):
            with self.assertRaisesRegex(RuntimeError, "resnet18"):
                PatternClassifier("legacy.npz")
            classifier = PatternClassifier("legacy.npz", architecture="legacy")
            self.assertIsInstance(classifier.model, LegacyResNet)
            self.assertIn(classifier(np.zeros((128, 128), np.uint8)), range(1, 7))

    def test_restricted_loading(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.npz"
            np.savez(path, bad=np.array([None], dtype=object))
            with self.assertRaises(ValueError):
                PatternClassifier(path)
            path = path.with_suffix(".pth")
            if "weights_only" in signature(torch.load).parameters:
                torch.save(ResNet18().state_dict(), path)
                self.assertIsInstance(PatternClassifier(path).model, ResNet18)
            else:
                with self.assertRaisesRegex(RuntimeError, "weights_only"):
                    PatternClassifier(path)
