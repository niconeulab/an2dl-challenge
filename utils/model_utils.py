from models import model1, dinov3

NUM_CLASSES = 10

# Name in the config -> model file. A new model only needs one line here.
MODELS = {
    "convnext": model1,
    "dinov3": dinov3,
}


def build_model(cfg, pretrained=True):
    # cfg["model"]["name"] picks the model.
    # No "model" section in the config -> ConvNeXt, exactly as before.
    name = cfg.get("model", {}).get("name", "convnext")
    print(f"Model: {name} ({MODELS[name].MODEL_NAME})")
    return MODELS[name].build_model(pretrained=pretrained)