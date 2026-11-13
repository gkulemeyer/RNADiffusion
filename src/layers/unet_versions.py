import torch.nn as nn

from .simpleunet import ResBlock, SimpleUNet


# =============================================================================
# ResBlock_kd
# =============================================================================
class ResBlock_kd(ResBlock):
    """
    k:  tamaño de kernel de conv1 y conv2
    d:  dilatación de conv2
    d1: dilatación de conv1 (por defecto 1, sin dilatar, para evitar gridding)
    """
    def __init__(self, in_c, out_c, time_emb_dim, k=3, d=1, d1=1):
        super().__init__(in_c, out_c, time_emb_dim)
        self.conv1 = nn.Conv2d(in_c, out_c, k, padding=d1 * (k - 1) // 2, dilation=d1)
        self.conv2 = nn.Conv2d(out_c, out_c, k, padding=d * (k - 1) // 2, dilation=d)


# =============================================================================
# Kernels grandes
# =============================================================================
class Unet_k5(SimpleUNet):                      # C1: k5 en todo                         (1.66 M con bd=32)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.inc  = ResBlock_kd(in_channels, base_dim, time_dim, k=5)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 4, time_dim, k=5)
        self.bot2 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.dec2 = ResBlock_kd(base_dim * 3, base_dim, time_dim, k=5)


class Unet_k7(SimpleUNet):                      # k7 en todo                             (3.13 M)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.inc  = ResBlock_kd(in_channels, base_dim, time_dim, k=7)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=7)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 4, time_dim, k=7)
        self.bot2 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=7)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=7)
        self.dec2 = ResBlock_kd(base_dim * 3, base_dim, time_dim, k=7)


# =============================================================================
# Dilatación
# =============================================================================
class unet_k3_k3d2_k3d2_bw4(SimpleUNet):                # C2: dil 2 solo en conv2, L/2 y L/4      (685 K)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        # inc y dec2 se heredan (k3, sin dilatar)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=3, d=2)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 4, time_dim, k=3, d=2)
        self.bot2 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=2)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=2)


class unet_k3_k3dd2_k3dd2_bw4(SimpleUNet):                # dil 2 en conv1 y conv2, L/2 y L/4       (685 K, con)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=3, d=2, d1=2)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 4, time_dim, k=3, d=2, d1=2)
        self.bot2 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=2, d1=2)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=2, d1=2)


class unet_k3_k3d2_k3d4_bw4(SimpleUNet):                 # C3: dil progresiva 1 / 2 / 4            (685 K, RF ≈ 119)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=3, d=2)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=2)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 4, time_dim, k=3, d=4)
        self.bot2 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=4)


# =============================================================================
# Bottleneck
# =============================================================================
class unet_k3_k3_k3_bw1(SimpleUNet):           # bottleneck 2b -> b -> 2b                (411 K)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 1, time_dim)
        self.bot2 = ResBlock_kd(base_dim * 1, base_dim * 2, time_dim)


class unet_k3_k3_k3_bw2(SimpleUNet):           # bottleneck 2b -> 2b -> 2b               (476 K)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim)
        self.bot2 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim)


# =============================================================================
# Combinaciones
# =============================================================================
class unet_k7_k5_k3d2_bw4(SimpleUNet):                 # C4: k7 / k5 / k3+dil2                   (1.21 M, RF ≈ 111)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.inc  = ResBlock_kd(in_channels, base_dim, time_dim, k=7)
        self.dec2 = ResBlock_kd(base_dim * 3, base_dim, time_dim, k=7)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 4, time_dim, k=3, d=2)
        self.bot2 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=3, d=2)


class unet_k7_k5_k3d2_bw2(SimpleUNet):            # C5: pirámide + bottleneck 2b             (998 K, RF ≈ 111)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.inc  = ResBlock_kd(in_channels, base_dim, time_dim, k=7)
        self.dec2 = ResBlock_kd(base_dim * 3, base_dim, time_dim, k=7)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim, k=3, d=2)
        self.bot2 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim, k=3, d=2)


class unet_k5_k5d2_k3d4_bw2(SimpleUNet):                   # C6: k5 arriba, dil 2/4, bottleneck 2b     (862 K, RF ≈ 151)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.inc  = ResBlock_kd(in_channels, base_dim, time_dim, k=5)
        self.dec2 = ResBlock_kd(base_dim * 3, base_dim, time_dim, k=5)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=5, d=2)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=5, d=2)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim, k=3, d=4)
        self.bot2 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim, k=3, d=4)


class unet_k5_k5_k5_bw2(SimpleUNet):                 # C7: k5 en todo + bottleneck 2b           (1.12 M, RF ≈ 119)
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4
        self.inc  = ResBlock_kd(in_channels, base_dim, time_dim, k=5)
        self.enc2 = ResBlock_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.bot1 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim, k=5)
        self.bot2 = ResBlock_kd(base_dim * 2, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlock_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.dec2 = ResBlock_kd(base_dim * 3, base_dim, time_dim, k=5)