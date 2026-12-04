
import timm

MODEL_NAME = "convnext_tiny.in12k_ft_in1k"
NUM_CLASSES = 10


def build_model(pretrained=True, freeze_backbone=False):
    model = timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        num_classes=NUM_CLASSES
    )

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

        for param in model.head.parameters():
            param.requires_grad = True

    return model
