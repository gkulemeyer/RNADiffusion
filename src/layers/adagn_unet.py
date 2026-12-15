import torch as tr
import torch.nn as nn

from .simpleunet import SimpleUNet


class ResBlockAdaGN_k5(nn.Module):
    def __init__(self, in_c, out_c, time_emb_dim, d1=1, d2=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_c, out_c, 5, padding=2 * d1, dilation=d1)
        self.norm1 = nn.GroupNorm(8, out_c)
        self.act1 = nn.SiLU()

        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, 2 * out_c),
        )

        self.conv2 = nn.Conv2d(out_c, out_c, 5, padding=2 * d2, dilation=d2)
        self.norm2 = nn.GroupNorm(8, out_c)
        self.act2 = nn.SiLU()

        self.shortcut = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x, time_emb):
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.conv2(h)

        scale, shift = self.mlp(time_emb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.act2(h)

        return h + self.shortcut(x)


class AdaGN1_k5_UNet(SimpleUNet):
    def __init__(self, in_channels=18, out_channels=2, base_dim=64):
        super().__init__(in_channels, out_channels, base_dim)

        b = base_dim
        time_dim = 4 * b

        # Encoder
        self.inc = ResBlockAdaGN_k5(in_channels, b, time_dim)
        self.enc2 = ResBlockAdaGN_k5(b, 2 * b, time_dim)

        # Bottleneck
        self.bot1 = ResBlockAdaGN_k5(2 * b, 4 * b, time_dim)
        self.bot2 = ResBlockAdaGN_k5(4 * b, 2 * b, time_dim)

        # Decoder
        self.dec1 = ResBlockAdaGN_k5(4 * b, 2 * b, time_dim)
        self.dec2 = ResBlockAdaGN_k5(3 * b, b, time_dim)


class unet_k5_2bot_v3(AdaGN1_k5_UNet):
    def __init__(self, in_channels=18, out_channels=2, base_dim=32):
        super().__init__(in_channels, out_channels, base_dim)

        b = base_dim
        time_dim = 4 * b

        # Rama larga con dilataciones
        self.bot1_long = ResBlockAdaGN_k5(2 * b, 4 * b, time_dim, d1=1, d2=2)
        self.bot2_long = ResBlockAdaGN_k5(4 * b, 2 * b, time_dim, d1=3, d2=5)
        self.conv1x1 = nn.Conv2d(4 * b, 2 * b, 1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        # Encoder
        x1 = self.inc(x, t_emb)
        x2 = self.enc2(self.down1(x1), t_emb)
        x3 = self.down2(x2)

        # Bottlenecks en paralelo
        short = self.bot1(x3, t_emb)
        short = self.bot2(short, t_emb)

        long = self.bot1_long(x3, t_emb)
        long = self.bot2_long(long, t_emb)

        h = self.conv1x1(tr.cat([short, long], dim=1))

        # Decoder
        h = self.dec1(tr.cat([self.up1(h), x2], dim=1), t_emb)
        h = self.dec2(tr.cat([self.up2(h), x1], dim=1), t_emb)

        return self.outc(h)