class AHSM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = max(dim // 4, 16)

        self.band_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 4, 1),
            nn.Sigmoid(),
        )
        self.edge_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(),
        )

    def _dwt(self, x):
        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0
        x_low = x01 + x02
        x_high = x01 - x02

        LL = x_low[:, :, :, 0::2] + x_low[:, :, :, 1::2]
        LH = x_low[:, :, :, 0::2] - x_low[:, :, :, 1::2]
        HL = x_high[:, :, :, 0::2] + x_high[:, :, :, 1::2]
        HH = x_high[:, :, :, 0::2] - x_high[:, :, :, 1::2]
        return LL, LH, HL, HH

    def _idwt(self, LL, LH, HL, HH):
        batch, channels, height, width = LL.shape
        x = torch.zeros(
            batch, channels, height * 2, width * 2,
            device=LL.device, dtype=LL.dtype
        )

        x_low = torch.zeros(
            batch, channels, height, width * 2,
            device=LL.device, dtype=LL.dtype
        )
        x_low[:, :, :, 0::2] = LL + LH
        x_low[:, :, :, 1::2] = LL - LH

        x_high = torch.zeros_like(x_low)
        x_high[:, :, :, 0::2] = HL + HH
        x_high[:, :, :, 1::2] = HL - HH

        x[:, :, 0::2, :] = x_low + x_high
        x[:, :, 1::2, :] = x_low - x_high
        return x

    def forward(self, x):
        _, _, height, width = x.shape
        pad_h, pad_w = height % 2, width % 2

        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        LL, LH, HL, HH = self._dwt(x)
        gates = self.band_gate(x)

        LL = LL * (1.0 + gates[:, 0:1])
        LH = LH * (1.0 + gates[:, 1:2])
        HL = HL * (1.0 + gates[:, 2:3])
        HH = HH * (1.0 + gates[:, 3:4])

        high_rec = self._idwt(torch.zeros_like(LL), LH, HL, HH)

        if pad_h or pad_w:
            high_rec = high_rec[:, :, :height, :width]

        return self.edge_conv(high_rec)