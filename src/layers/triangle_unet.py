import torch as tr
import torch.nn as nn
from .simpleunet import SimpleUNet


class TriangleUpdate(nn.Module):
    """
    Idea 2: actualización triangular multiplicativa (AlphaFold, simplificada).
        t_ij = (1/L) Σ_k a_ik · a_jk     (a = b -> t simétrico)
    (i,j) recibe información de todos los pares (i,k) y (j,k):
    "si i y j ya tienen compañero en otro sitio, (i,j) es menos probable".
    Coste O(L³ · hidden_dim) en la resolución donde se aplique.
    """
    def __init__(self, channels, hidden_dim=32, symmetric=True):
        super().__init__()
        self.symmetric = symmetric
        self.norm = nn.GroupNorm(8, channels)

        self.proj_a = nn.Conv2d(channels, hidden_dim, 1)
        self.gate_a = nn.Conv2d(channels, hidden_dim, 1)
        if not symmetric:
            self.proj_b = nn.Conv2d(channels, hidden_dim, 1)
            self.gate_b = nn.Conv2d(channels, hidden_dim, 1)

        self.norm_t = nn.GroupNorm(min(8, hidden_dim), hidden_dim)
        self.out = nn.Conv2d(hidden_dim, channels, 1)
        self.gate_out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)          # empieza como identidad
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == W, "TriangleUpdate necesita un mapa cuadrado"
        h = self.norm(x)

        a = tr.sigmoid(self.gate_a(h)) * self.proj_a(h)              # [B, c, L, L]
        b = a if self.symmetric else tr.sigmoid(self.gate_b(h)) * self.proj_b(h)

        # t_ij = Σ_k a_ik · b_jk   (en fp32 para estabilidad con AMP)
        t = tr.einsum("bcik,bcjk->bcij", a.float(), b.float()) / W
        t = self.norm_t(t.to(x.dtype))

        return x + tr.sigmoid(self.gate_out(h)) * self.out(t)


 
class TriangleBot_UNet(SimpleUNet):
    def __init__(self, in_channels=18, out_channels=2, base_dim=64,
                 hidden_dim=32, symmetric=True):
        """
        in_channels=18: 16 (Pair Rep) + 2 (Noisy One-Hot Contact Map)
        out_channels=2: Logits: 0 (no-contact), 1 (contact)
        """
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        self.tri = TriangleUpdate(base_dim * 4, hidden_dim, symmetric)

    def forward(self, x, t):
        ## x shape: [Batch, 18, L, L]   (shapes para base_dim=32)
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)      # [B, 32, L, L]
        x2 = self.down1(x1)          # [B, 32, L/2, L/2]
        x2 = self.enc2(x2, t_emb)    # [B, 64, L/2, L/2]
        x3 = self.down2(x2)          # [B, 64, L/4, L/4]

        x3 = self.bot1(x3, t_emb)    # [B, 128, L/4, L/4]
        x3 = self.tri(x3)            # [B, 128, L/4, L/4]  <- triángulo
        x3 = self.bot2(x3, t_emb)    # [B, 64, L/4, L/4]

        x_up1 = self.up1(x3)                    # [B, 64, L/2, L/2]
        x_up1 = tr.cat([x_up1, x2], dim=1)      # Concat: 64 + 64 = 128
        x_up1 = self.dec1(x_up1, t_emb)         # [B, 64, L/2, L/2]

        x_up2 = self.up2(x_up1)                 # [B, 64, L, L]
        x_up2 = tr.cat([x_up2, x1], dim=1)      # Concat: 64 + 32 = 96
        x_up2 = self.dec2(x_up2, t_emb)         # [B, 32, L, L]

        logits = self.outc(x_up2)    # [B, 2, L, L]
        return logits

 
class TriangleIn_UNet(SimpleUNet):
    def __init__(self, in_channels=18, out_channels=2, base_dim=64,
                 hidden_dim=32, symmetric=True):
        """
        in_channels=18: 16 (Pair Rep) + 2 (Noisy One-Hot Contact Map)
        out_channels=2: Logits: 0 (no-contact), 1 (contact)
        """
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)
        self.tri = TriangleUpdate(base_dim, hidden_dim, symmetric)

    def forward(self, x, t):
        ## x shape: [Batch, 18, L, L]   (shapes para base_dim=32)
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)      # [B, 32, L, L]
        x1 = self.tri(x1)            # [B, 32, L, L]  <- triángulo (también va al skip)
        x2 = self.down1(x1)          # [B, 32, L/2, L/2]
        x2 = self.enc2(x2, t_emb)    # [B, 64, L/2, L/2]
        x3 = self.down2(x2)          # [B, 64, L/4, L/4]

        x3 = self.bot1(x3, t_emb)    # [B, 128, L/4, L/4]
        x3 = self.bot2(x3, t_emb)    # [B, 64, L/4, L/4]

        x_up1 = self.up1(x3)                    # [B, 64, L/2, L/2]
        x_up1 = tr.cat([x_up1, x2], dim=1)      # Concat: 64 + 64 = 128
        x_up1 = self.dec1(x_up1, t_emb)         # [B, 64, L/2, L/2]

        x_up2 = self.up2(x_up1)                 # [B, 64, L, L]
        x_up2 = tr.cat([x_up2, x1], dim=1)      # Concat: 64 + 32 = 96
        x_up2 = self.dec2(x_up2, t_emb)         # [B, 32, L, L]

        logits = self.outc(x_up2)    # [B, 2, L, L]
        return logits