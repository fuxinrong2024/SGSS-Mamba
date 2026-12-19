class PSFB(nn.Module):
    def __init__(self, dim, state_dim=16):
        super().__init__()
        self.input_proj = nn.Conv2d(dim + 1, state_dim, kernel_size=1)
        self.state_update = nn.Sequential(
            nn.Linear(state_dim * 2, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, state_dim),
        )
        self.state_mix = nn.Parameter(torch.tensor(0.0))
        self.route = nn.Sequential(
            nn.Linear(state_dim, max(state_dim // 2, 4)),
            nn.GELU(),
            nn.Linear(max(state_dim // 2, 4), 1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _high_frequency_energy(x):
        dh = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        dv = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        dh = F.pad(dh, (0, 0, 0, 1))
        dv = F.pad(dv, (0, 1, 0, 0))
        return (dh + dv).mean(dim=1, keepdim=True)

    def forward(self, x, previous_state=None):
        # x shape: [B, H, W, C]
        x_img = x.permute(0, 3, 1, 2).contiguous()
        edge_energy = self._high_frequency_energy(x_img)
        state_input = torch.cat([x_img, edge_energy], dim=1)

        current = F.adaptive_avg_pool2d(
            self.input_proj(state_input), 1
        ).flatten(1)

        if previous_state is None:
            previous_state = torch.zeros_like(current)

        candidate = self.state_update(
            torch.cat([current, previous_state], dim=1)
        )
        mix = torch.sigmoid(self.state_mix)
        state = mix * previous_state + (1.0 - mix) * candidate

        stage_weight = self.route(state).view(x.shape[0], 1, 1, 1)
        return stage_weight, state