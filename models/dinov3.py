import timm

# DINOv3 ViT-Base, general pre-trained weights (web images, "lvd1689m").
# NOT the "sat493m" versions: those are satellite images, keep away from domain-specific weights.
MODEL_NAME = "vit_base_patch16_dinov3.lvd1689m"
NUM_CLASSES = 10


def build_model(pretrained=True):
    # timm sets this model up for 256x256 input with ImageNet mean/std,
    # exactly what our data_utils.py already produces, so nothing else changes for the data.
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES)