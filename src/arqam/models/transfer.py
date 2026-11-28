"""
ResNet18 transfer learning model.

Owner   : M4 (Abdullah)
Sources : Hand_bags&Shoes (torchvision, Resize 224), project Phase 3
"""
# TODO (M4):
#   [ ] resnet18(weights=ResNet18_Weights.DEFAULT); model.fc = nn.Linear(512, 10)
#   [ ] to_input: Grayscale(3) -> Resize(224) -> ToTensor -> Normalize(ImageNet mean/std)
#   [ ] load() -> (model, to_input) with the SAME interface as the CNN

def build():
    raise NotImplementedError


def load():
    raise NotImplementedError
