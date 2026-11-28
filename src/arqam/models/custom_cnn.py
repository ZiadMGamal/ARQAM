"""
ArqamNet - Custom CNN trained from scratch.

Owner   : M3 (Andrew)
Sources : CNN step-by-step.html, Fashion_example3, HODL (dropout, torchinfo)
"""
# TODO (M3):
#   [ ] Conv2d(1,32,3) ReLU MaxPool(2) Conv2d(32,64,3) ReLU MaxPool(2) Flatten Linear(1600,128) ReLU Dropout(0.3) Linear(128,10)
#   [ ] load() -> (model, to_input) where to_input(np28) -> tensor (1, 1, 28, 28)

from torch import nn


def build() -> nn.Module:
    raise NotImplementedError


def load():
    raise NotImplementedError
