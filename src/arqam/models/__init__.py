"""load_model(name) -> (model, to_input)   CONTRACT 3 - name in {"cnn", "resnet18"}"""


def load_model(name: str):
    if name == "cnn":
        from .custom_cnn import load
    elif name == "resnet18":
        from .transfer import load
    else:
        raise ValueError(f"unknown model: {name}")
    return load()
