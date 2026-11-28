"""
Fine-tune ResNet18 -> models/arqam_resnet18.pth (run on Colab GPU)

Owner   : M4 (Abdullah)
Sources : HODL engine via engine.py
"""
# TODO (M4):
#   [ ] stage 1: freeze backbone, train fc 5 epochs lr=1e-3
#   [ ] stage 2: unfreeze layer4, 5 epochs lr=1e-4
