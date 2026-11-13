import torch as tr
import torch.nn as nn
from .simpleunet import SimpleUNet
from .attn_unet import MultiHeadSelfAttention
from .dit_unet import sincos_pos_emb_2d


def modulate2d(x, shift, scale):
    # x: [B, H, W, D], shift/scale: [B, D]
    return x * (1 + scale[:, None, None, :]) + shift[:, None, None, :]


class AxialDiTBlock(nn.Module):
    """
    Bloque DiT con atención axial y adaLN-Zero:
        x -> atención por filas -> atención por columnas -> MLP
    Cada posición (i, j) atiende solo a su fila i y después a su columna j.
    Coste O(H·W·(H+W)) en lugar de O((H·W)²).
    """
    def __init__(self, hidden_size, cond_dim, num_heads=4, mlp_ratio=4.0,
                 dropout=0.0, tie_row_col=False):
        super().__init__()
        self.norm_row = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.row_attn = MultiHeadSelfAttention(hidden_size, num_heads)

        self.norm_col = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # tie_row_col=True: filas y columnas comparten pesos (natural para mapas simétricos)
        self.col_attn = self.row_attn if tie_row_col else MultiHeadSelfAttention(hidden_size, num_heads)

        self.norm_mlp = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        self.drop = nn.Dropout(dropout)

        # adaLN-Zero: (shift, scale, gate) x (filas, columnas, MLP) = 9 vectores
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 9 * hidden_size),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        # x: [B, H, W, D], c: [B, cond_dim]
        B, H, W, D = x.shape
        (shift_r, scale_r, gate_r,
         shift_c, scale_c, gate_c,
         shift_m, scale_m, gate_m) = self.adaLN_modulation(c).chunk(9, dim=1)

        # 1) Atención por filas: cada fila i es una secuencia de W tokens
        h = modulate2d(self.norm_row(x), shift_r, scale_r)
        h = self.row_attn(h.reshape(B * H, W, D)).reshape(B, H, W, D)
        x = x + gate_r[:, None, None, :] * self.drop(h)

        # 2) Atención por columnas: cada columna j es una secuencia de H tokens
        h = modulate2d(self.norm_col(x), shift_c, scale_c)
        h = h.transpose(1, 2).reshape(B * W, H, D)               # [B*W, H, D]
        h = self.col_attn(h).reshape(B, W, H, D).transpose(1, 2)  # [B, H, W, D]
        x = x + gate_c[:, None, None, :] * self.drop(h)

        # 3) MLP por posición
        h = modulate2d(self.norm_mlp(x), shift_m, scale_m)
        x = x + gate_m[:, None, None, :] * self.drop(self.mlp(h))
        return x


class SymAxialDiTBlock(nn.Module):
    """
    Atención axial para mapas simétricos (requiere H == W):
        h = sim(norm(x));  r = AtencionFilas(h);  x += gate * (r + rᵀ)
    r[i,j] resume la fila i y r[j,i] la fila j (= columna j por simetría),
    así que una sola pasada da fila + columna: la mitad de coste que AxialDiTBlock.
    La salida de la atención es simétrica (equivariante a trasponer).
    """
    def __init__(self, hidden_size, cond_dim, num_heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm_attn = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads)

        self.norm_mlp = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        self.drop = nn.Dropout(dropout)

        # adaLN-Zero: (shift, scale, gate) x (atención, MLP) = 6 vectores
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_size),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        # x: [B, H, W, D] con H == W
        B, H, W, D = x.shape
        assert H == W, "SymAxialDiTBlock necesita un mapa cuadrado"
        (shift_a, scale_a, gate_a,
         shift_m, scale_m, gate_m) = self.adaLN_modulation(c).chunk(6, dim=1)

        # 1) Simetrizar y una sola pasada de atención por filas
        h = modulate2d(self.norm_attn(x), shift_a, scale_a)
        h = 0.5 * (h + h.transpose(1, 2))
        r = self.attn(h.reshape(B * H, W, D)).reshape(B, H, W, D)
        r = r + r.transpose(1, 2)                                 # fila i + columna j
        x = x + gate_a[:, None, None, :] * self.drop(r)

        # 2) MLP por posición
        h = modulate2d(self.norm_mlp(x), shift_m, scale_m)
        x = x + gate_m[:, None, None, :] * self.drop(self.mlp(h))
        return x


class AxialDiTStack(nn.Module):
    """Pasa [B, C, H, W] a [B, H, W, C], aplica `depth` bloques axiales y vuelve."""
    def __init__(self, channels, cond_dim, depth=2, num_heads=4, mlp_ratio=4.0,
                 dropout=0.0, tie_row_col=False, use_pos_emb=True, symmetric=False):
        super().__init__()
        self.use_pos_emb = use_pos_emb
        if symmetric:
            blocks = [SymAxialDiTBlock(channels, cond_dim, num_heads, mlp_ratio, dropout)
                      for _ in range(depth)]
        else:
            blocks = [AxialDiTBlock(channels, cond_dim, num_heads, mlp_ratio, dropout, tie_row_col)
                      for _ in range(depth)]
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, time_emb):
        B, C, H, W = x.shape
        h = x.permute(0, 2, 3, 1)                                     # [B, H, W, C]
        if self.use_pos_emb:
            pos = sincos_pos_emb_2d(H, W, C, x.device).reshape(H, W, C)
            h = h + pos.to(h.dtype)[None]
        for blk in self.blocks:
            h = blk(h, time_emb)
        return h.permute(0, 3, 1, 2).contiguous()                     # [B, C, H, W]


class AxialDiT_UNet(SimpleUNet):
    def __init__(self, in_channels=18, out_channels=2, base_dim=64,
                 depth=2, num_heads=4, mlp_ratio=4.0, dropout=0.0,
                 tie_row_col=False, use_pos_emb=True, symmetric=False):
        """
        in_channels=18: 16 (Pair Rep) + 2 (Noisy One-Hot Contact Map)
        out_channels=2: Logits: 0 (no-contact), 1 (contact)
        """
        super().__init__(in_channels=in_channels, out_channels=out_channels, base_dim=base_dim)

        # Bottleneck: bot1 -> Axial DiT x depth -> bot2
        time_dim = base_dim * 4
        self.dit = AxialDiTStack(base_dim * 4, time_dim, depth, num_heads,
                                 mlp_ratio, dropout, tie_row_col, use_pos_emb, symmetric)

    def forward(self, x, t):
        ## x shape: [Batch, 18, L, L]
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)      # [B, 64, L, L]
        x2 = self.down1(x1)          # [B, 64, L/2, L/2]
        x2 = self.enc2(x2, t_emb)    # [B, 128, L/2, L/2]
        x3 = self.down2(x2)          # [B, 128, L/4, L/4]

        x3 = self.bot1(x3, t_emb)    # [B, 256, L/4, L/4]
        x3 = self.dit(x3, t_emb)     # [B, 256, L/4, L/4]
        x3 = self.bot2(x3, t_emb)    # [B, 128, L/4, L/4]

        x_up1 = self.up1(x3)                    # [B, 128, L/2, L/2]
        x_up1 = tr.cat([x_up1, x2], dim=1)      # Concat: 128 + 128 = 256
        x_up1 = self.dec1(x_up1, t_emb)         # [B, 128, L/2, L/2]

        x_up2 = self.up2(x_up1)                 # [B, 128, L, L]
        x_up2 = tr.cat([x_up2, x1], dim=1)      # Concat: 128 + 64 = 192
        x_up2 = self.dec2(x_up2, t_emb)         # [B, 64, L, L]

        logits = self.outc(x_up2)    # [B, 2, L, L]
        logits = 0.5 * (logits + logits.transpose(-1, -2)) # symmetric
        return logits