import torch.nn as nn
import torch as tr

from .simpleunet import ResBlock, SimpleUNet, SinusoidalPosEmb
from .AdaGNunet import ResBlockAdaGN1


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

class ResBlockAdaGN_kd(ResBlockAdaGN1):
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


class unet_k5_2bot(SimpleUNet):
    """
    U-Net k5 con dos bottlenecks en paralelo:
      - corto: k5 sin dilatar        (RF ≈ 119 px)  -> tRNA, 5S, SRP corta
      - largo: k5 con dilatación 4   (RF ≈ 215 px)  -> SRP larga, RNase P, tmRNA
    Las salidas se concatenan y una conv 1x1 las combina antes de up1.

    Parámetros: ~1.49 M con base_dim=24, ~2.63 M con base_dim=32.
    """
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4

        # Encoder / decoder (k5)
        self.inc  = ResBlockAdaGN_kd(in_channels, base_dim, time_dim, k=5)
        self.enc2 = ResBlockAdaGN_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.dec2 = ResBlockAdaGN_kd(base_dim * 3, base_dim, time_dim, k=5)

        # Bottleneck corto (reutiliza los nombres bot1/bot2 del padre)
        self.bot1 = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=5)
        self.bot2 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5)

        # Bottleneck largo: dilataciones (conv1, conv2) = (1, 3) y (7, 11)
        self.bot1_long = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=5, d1=1, d=3)
        self.bot2_long = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5, d1=7, d=11)
        
        # Combinación de las dos ramas: concat (2b + 2b) -> 2b
        self.conv1x1 = nn.Conv2d(base_dim * 4, base_dim * 2, kernel_size=1)

    def forward(self, x, t):
        ## x shape: [Batch, 18, L, L]
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)      # [B, b, L, L]
        x2 = self.down1(x1)          # [B, b, L/2, L/2]
        x2 = self.enc2(x2, t_emb)    # [B, 2b, L/2, L/2]
        x3 = self.down2(x2)          # [B, 2b, L/4, L/4]

        # Rama corta
        x3_short = self.bot1(x3, t_emb)                # [B, 4b, L/4, L/4]
        x3_short = self.bot2(x3_short, t_emb)          # [B, 2b, L/4, L/4]

        # Rama larga
        x3_long = self.bot1_long(x3, t_emb)            # [B, 4b, L/4, L/4]
        x3_long = self.bot2_long(x3_long, t_emb)       # [B, 2b, L/4, L/4]

        # Combinación
        x3 = self.conv1x1(tr.cat([x3_short, x3_long], dim=1))   # [B, 2b, L/4, L/4]

        x_up1 = self.up1(x3)                    # [B, 2b, L/2, L/2]
        x_up1 = tr.cat([x_up1, x2], dim=1)      # [B, 4b, L/2, L/2]
        x_up1 = self.dec1(x_up1, t_emb)         # [B, 2b, L/2, L/2]

        x_up2 = self.up2(x_up1)                 # [B, 2b, L, L]
        x_up2 = tr.cat([x_up2, x1], dim=1)      # [B, 3b, L, L]
        x_up2 = self.dec2(x_up2, t_emb)         # [B, b, L, L]

        logits = self.outc(x_up2)    # [B, 2, L, L]
        return logits


class unet_k5_2bot_v2(unet_k5_2bot):
    # Rama corta con kernel 3.
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)
        time_dim = base_dim * 4

        self.bot1 = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=3)
        self.bot2 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=3)


class unet_k5_2bot_v3(unet_k5_2bot):
    # Rama larga con kernel 5 y dilatación moderada.
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)
        time_dim = base_dim * 4

        self.bot1_long = ResBlockAdaGN_kd(
            base_dim * 2, base_dim * 4, time_dim, k=5, d1=1, d=2
        )
        self.bot2_long = ResBlockAdaGN_kd(
            base_dim * 4, base_dim * 2, time_dim, k=5, d1=3, d=5
        )


class unet_k5_2bot_v4(unet_k5_2bot):
    # Rama larga con kernel 3 y las dilataciones del base.
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)
        time_dim = base_dim * 4

        self.bot1_long = ResBlockAdaGN_kd(
            base_dim * 2, base_dim * 4, time_dim, k=3, d1=1, d=3
        )
        self.bot2_long = ResBlockAdaGN_kd(
            base_dim * 4, base_dim * 2, time_dim, k=3, d1=7, d=11
        )


class unet_k5_2bot_v5(unet_k5_2bot):
    # Kernel 3 en ambas ramas del bottleneck.
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)
        time_dim = base_dim * 4

        self.bot1 = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=3)
        self.bot2 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=3)

        self.bot1_long = ResBlockAdaGN_kd(
            base_dim * 2, base_dim * 4, time_dim, k=3, d1=1, d=3
        )
        self.bot2_long = ResBlockAdaGN_kd(
            base_dim * 4, base_dim * 2, time_dim, k=3, d1=7, d=11
        )


class unet_k5_2bot_v6(unet_k5_2bot):
    # Rama larga de ~500 posiciones sobre la entrada con kernel 5.
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)
        time_dim = base_dim * 4

        self.bot1_long = ResBlockAdaGN_kd(
            base_dim * 2, base_dim * 4, time_dim, k=5, d1=1, d=4
        )
        self.bot2_long = ResBlockAdaGN_kd(
            base_dim * 4, base_dim * 2, time_dim, k=5, d1=10, d=15
        )


class unet_k5_2bot_v7(unet_k5_2bot):
    # Rama larga de ~500 posiciones sobre la entrada con kernel 7.
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)
        time_dim = base_dim * 4

        self.bot1_long = ResBlockAdaGN_kd(
            base_dim * 2, base_dim * 4, time_dim, k=7, d1=1, d=3
        )
        self.bot2_long = ResBlockAdaGN_kd(
            base_dim * 4, base_dim * 2, time_dim, k=7, d1=6, d=10
        )

class unet_k5_2bot_dp(SimpleUNet):
    """
    U-Net k5 con dos bottlenecks en paralelo + dropout.
      - dropout:  Dropout2d (apaga canales completos) en la salida de cada rama
                  del bottleneck y después de dec1.
      - p_branch: probabilidad por muestra de apagar una rama entera del bottleneck
                  (la otra se escala x2). Obliga a que ambas ramas sean útiles por sí solas.
    """
    def __init__(self, in_channels=18, out_channels=2, base_dim=32,
                 dropout=0.1, p_branch=0.0):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4

        self.inc  = ResBlockAdaGN_kd(in_channels, base_dim, time_dim, k=5)
        self.enc2 = ResBlockAdaGN_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.dec2 = ResBlockAdaGN_kd(base_dim * 3, base_dim, time_dim, k=5)

        self.bot1 = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=5)
        self.bot2 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5)

        self.bot1_long = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=5, d1=1, d=3)
        self.bot2_long = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5, d1=7, d=11)

        self.conv1x1 = nn.Conv2d(base_dim * 4, base_dim * 2, kernel_size=1)

        # Dropout
        self.drop_short = nn.Dropout2d(dropout)
        self.drop_long  = nn.Dropout2d(dropout)
        self.drop_dec1  = nn.Dropout2d(dropout)
        self.p_branch   = p_branch

    def _branch_drop(self, a, b):
        """Apaga una rama completa por muestra (solo en train); la otra se duplica."""
        if not self.training or self.p_branch <= 0:
            return a, b
        r = tr.rand(a.shape[0], 1, 1, 1, device=a.device)
        drop_a = (r < self.p_branch / 2).to(a.dtype)
        drop_b = ((r >= self.p_branch / 2) & (r < self.p_branch)).to(a.dtype)
        a = a * (1 - drop_a) * (1 + drop_b)
        b = b * (1 - drop_b) * (1 + drop_a)
        return a, b

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)
        x2 = self.down1(x1)
        x2 = self.enc2(x2, t_emb)
        x3 = self.down2(x2)

        # Rama corta
        x3_short = self.bot1(x3, t_emb)
        x3_short = self.bot2(x3_short, t_emb)
        x3_short = self.drop_short(x3_short)

        # Rama larga
        x3_long = self.bot1_long(x3, t_emb)
        x3_long = self.bot2_long(x3_long, t_emb)
        x3_long = self.drop_long(x3_long)

        # Drop de rama completa (opcional)
        x3_short, x3_long = self._branch_drop(x3_short, x3_long)

        x3 = self.conv1x1(tr.cat([x3_short, x3_long], dim=1))

        x_up1 = self.up1(x3)
        x_up1 = tr.cat([x_up1, x2], dim=1)
        x_up1 = self.dec1(x_up1, t_emb)
        x_up1 = self.drop_dec1(x_up1)

        x_up2 = self.up2(x_up1)
        x_up2 = tr.cat([x_up2, x1], dim=1)
        x_up2 = self.dec2(x_up2, t_emb)

        logits = self.outc(x_up2)
        return logits

class unet_k5_2bot_branchdp(SimpleUNet):
    """
    U-Net k5 con dos bottlenecks en paralelo + dropout.
      - dropout:  Dropout2d (apaga canales completos) en la salida de cada rama
                  del bottleneck y después de dec1.
      - p_branch: probabilidad por muestra de apagar una rama entera del bottleneck
                  (la otra se escala x2). Obliga a que ambas ramas sean útiles por sí solas.
    """
    def __init__(self, in_channels=18, out_channels=2, base_dim=32,
                 dropout=0.1, p_branch=0.1):
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        time_dim = base_dim * 4

        self.inc  = ResBlockAdaGN_kd(in_channels, base_dim, time_dim, k=5)
        self.enc2 = ResBlockAdaGN_kd(base_dim, base_dim * 2, time_dim, k=5)
        self.dec1 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5)
        self.dec2 = ResBlockAdaGN_kd(base_dim * 3, base_dim, time_dim, k=5)

        self.bot1 = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=5)
        self.bot2 = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5)

        self.bot1_long = ResBlockAdaGN_kd(base_dim * 2, base_dim * 4, time_dim, k=5, d1=1, d=3)
        self.bot2_long = ResBlockAdaGN_kd(base_dim * 4, base_dim * 2, time_dim, k=5, d1=7, d=11)

        self.conv1x1 = nn.Conv2d(base_dim * 4, base_dim * 2, kernel_size=1)

        # Dropout
        self.drop_short = nn.Dropout2d(dropout)
        self.drop_long  = nn.Dropout2d(dropout)
        self.drop_dec1  = nn.Dropout2d(dropout)
        self.p_branch   = p_branch

    def _branch_drop(self, a, b):
        """Apaga una rama completa por muestra (solo en train); la otra se duplica."""
        if not self.training or self.p_branch <= 0:
            return a, b
        r = tr.rand(a.shape[0], 1, 1, 1, device=a.device)
        drop_a = (r < self.p_branch / 2).to(a.dtype)
        drop_b = ((r >= self.p_branch / 2) & (r < self.p_branch)).to(a.dtype)
        a = a * (1 - drop_a) * (1 + drop_b)
        b = b * (1 - drop_b) * (1 + drop_a)
        return a, b

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)
        x2 = self.down1(x1)
        x2 = self.enc2(x2, t_emb)
        x3 = self.down2(x2)

        # Rama corta
        x3_short = self.bot1(x3, t_emb)
        x3_short = self.bot2(x3_short, t_emb)
        x3_short = self.drop_short(x3_short)

        # Rama larga
        x3_long = self.bot1_long(x3, t_emb)
        x3_long = self.bot2_long(x3_long, t_emb)
        x3_long = self.drop_long(x3_long)

        # Drop de rama completa (opcional)
        x3_short, x3_long = self._branch_drop(x3_short, x3_long)

        x3 = self.conv1x1(tr.cat([x3_short, x3_long], dim=1))

        x_up1 = self.up1(x3)
        x_up1 = tr.cat([x_up1, x2], dim=1)
        x_up1 = self.dec1(x_up1, t_emb)
        x_up1 = self.drop_dec1(x_up1)

        x_up2 = self.up2(x_up1)
        x_up2 = tr.cat([x_up2, x1], dim=1)
        x_up2 = self.dec2(x_up2, t_emb)

        logits = self.outc(x_up2)
        return logits

class RelativeUNet(nn.Module):
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__()

        # Time Embedding
        time_dim = base_dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder
        self.inc = ResBlock(in_channels, base_dim, time_dim)
        self.down1 = nn.AvgPool2d(2)
        self.enc2 = ResBlock(base_dim, base_dim * 2, time_dim)
        self.down2 = nn.AvgPool2d(2)

        # Bottleneck
        self.bot1 = ResBlock(base_dim * 2, base_dim * 4, time_dim)
        self.bot2 = ResBlock(base_dim * 4, base_dim * 2, time_dim)

        # Decoder
        self.up1 = nn.ConvTranspose2d(base_dim * 2, base_dim * 2, 2, stride=2)
        self.dec1 = ResBlock(base_dim * 4, base_dim * 2, time_dim)
        self.up2 = nn.ConvTranspose2d(base_dim * 2, base_dim * 2, 2, stride=2)
        self.dec2 = ResBlock(base_dim * 3, base_dim, time_dim)

        self.outc = nn.Conv2d(base_dim, out_channels, 1)

        # posición relativa |i-j| -> mezcla aditiva sobre las features de inc
        self.rel = nn.Sequential(SinusoidalPosEmb(16), nn.Linear(16, base_dim))
        nn.init.zeros_(self.rel[1].weight) ; nn.init.zeros_(self.rel[1].bias)

    # agrega inf. relativa 
    def relpos(self, x):
        L = x.shape[-1]
        i = tr.arange(L, device=x.device)
        d = (i[None] - i[:, None]).abs().float()         # |i-j|, [L, L]
        return x + self.rel(d.flatten()).T.reshape(1, -1, L, L).to(x.dtype)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        x1 = self.relpos(self.inc(x, t_emb))   # CAMBIA: antes era  x1 = self.inc(x, t_emb)
        x2 = self.down1(x1)
        x2 = self.enc2(x2, t_emb)
        x3 = self.down2(x2)

        x3 = self.bot1(x3, t_emb)
        x3 = self.bot2(x3, t_emb)

        x_up1 = self.up1(x3)
        x_up1 = tr.cat([x_up1, x2], dim=1)
        x_up1 = self.dec1(x_up1, t_emb)

        x_up2 = self.up2(x_up1)
        x_up2 = tr.cat([x_up2, x1], dim=1)
        x_up2 = self.dec2(x_up2, t_emb)

        return self.outc(x_up2)