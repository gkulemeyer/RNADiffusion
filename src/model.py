from src.diffusion import DiffusionModel
from src.diffusion_extended import DiffusionModelWithLoss
from src.layers.simpleunet import SimpleUNet
from src.layers.symmetric_unet import SymmetricUNet
from src.layers.symmetric_ResNetunet import SymmetricResNetUNet_Hard, SymmetricResNetUNet_Soft
from src.layers.unet_versions import (
                                    Unet_k5, unet_k5_k5_k5_bw2, Unet_k7, unet_k3_k3d2_k3d2_bw4, unet_k3_k3dd2_k3dd2_bw4,
                                    unet_k7_k5_k3d2_bw4, unet_k7_k5_k3d2_bw2,unet_k3_k3d2_k3d4_bw4, unet_k3_k3_k3_bw1,
                                    unet_k3_k3_k3_bw2, unet_k3_k3d2_k3d4_bw4, unet_k3_k3_k3_bw1, unet_k3_k3_k3_bw2, 
                                    unet_k5_k5d2_k3d4_bw2,unet_k5_k5_k5_bw2, unet_k5_2bot,
                                    unet_k5_2bot_dp, unet_k5_2bot_branchdp,
                                    unet_k5_2bot_v2, unet_k5_2bot_v3, unet_k5_2bot_v4, unet_k5_2bot_v5, unet_k5_2bot_v6, unet_k5_2bot_v7
                                    )
from src.layers.exp_unet import convnextblock_unet, SelfAttn_UNet, DiT_UNet
from src.layers.AdaGNunet import AdaGN1_UNet, AdaGN1_k5_UNet, AdaGN2_UNet
from src.layers.triangle_unet import TriangleBot_UNet, TriangleIn_UNet
from src.layers.unet2 import SimpleUNetv2

MODEL_REGISTRY = {
    "base": DiffusionModel,
    "weighted": DiffusionModelWithLoss,
}
DIFFUSER_REGISTRY = {
    "simple_unet": SimpleUNet,
    "simple_unet_v2": SimpleUNetv2,
    "symmetric_unet": SymmetricUNet,
    "symmetric_resnet_unet_soft": SymmetricResNetUNet_Soft,
    "symmetric_resnet_unet_hard": SymmetricResNetUNet_Hard,
    "unet_k5": Unet_k5,
    "unet_k7": Unet_k7,
    "unet_k3_k3d2_k3d2_bw4":   unet_k3_k3d2_k3d2_bw4,
    "unet_k3_k3dd2_k3dd2_bw4": unet_k3_k3dd2_k3dd2_bw4,
    "unet_k3_k3d2_k3d4_bw4":   unet_k3_k3d2_k3d4_bw4,
    "unet_k3_k3_k3_bw1":       unet_k3_k3_k3_bw1,
    "unet_k3_k3_k3_bw2":       unet_k3_k3_k3_bw2,
    "unet_k7_k5_k3d2_bw4":     unet_k7_k5_k3d2_bw4,
    "unet_k7_k5_k3d2_bw2":     unet_k7_k5_k3d2_bw2,
    "unet_k5_k5d2_k3d4_bw2":   unet_k5_k5d2_k3d4_bw2,
    "unet_k5_k5_k5_bw2":       unet_k5_k5_k5_bw2,
    "convnext_unet": convnextblock_unet,  
    "selfattn_unet": SelfAttn_UNet,
    "dit_unet": DiT_UNet,
    "adagn1_unet": AdaGN1_UNet,
    "adagn2_unet": AdaGN2_UNet,
    "adagn1_k5_unet": AdaGN1_k5_UNet,
    "trianglebot_unet": TriangleBot_UNet,
    "trianglein_unet": TriangleIn_UNet,
    "unet_k5_2bot": unet_k5_2bot,
    "unet_k5_2bot_dp": unet_k5_2bot_dp,
    "unet_k5_2bot_branchdp": unet_k5_2bot_branchdp,
    "unet_k5_2bot_v2": unet_k5_2bot_v2,
    "unet_k5_2bot_v3": unet_k5_2bot_v3,
    "unet_k5_2bot_v4": unet_k5_2bot_v4,
    "unet_k5_2bot_v5": unet_k5_2bot_v5,
    "unet_k5_2bot_v6": unet_k5_2bot_v6,
    "unet_k5_2bot_v7": unet_k5_2bot_v7, 
}

def build_model(config):
    model_config = config["model"]
    model_type = model_config.get("type", "base")
    diffuser_type = model_config.get("diffuser", "simple_unet")

    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Modelo desconocido: {model_type!r}. "
            f"Opciones: {list(MODEL_REGISTRY)}"
        )
    model_cls = MODEL_REGISTRY[model_type]
    if diffuser_type not in DIFFUSER_REGISTRY:
        raise ValueError(
            f"Difusor desconocido: {diffuser_type!r}. "
            f"Opciones: {list(DIFFUSER_REGISTRY)}"
        )
    
    return model_cls(
        num_classes=model_config["num_classes"],
        time_steps=model_config["timesteps"],
        loss_type = model_config["loss_type"],
        diffuser=DIFFUSER_REGISTRY[diffuser_type],
        in_channels=model_config["in_channels"],
        out_channels=model_config["out_channels"],
        base_dim=model_config["base_dim"],
        **model_config.get("model_kwargs", {}),
    )
