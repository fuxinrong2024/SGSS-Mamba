class BDSF(nn.Module):
    @staticmethod
    def _highpass(x):
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        return x - blur

    @staticmethod
    def _edge_energy(x):
        dx = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        dy = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])

        dx = F.pad(dx, (0, 0, 0, 1))
        dy = F.pad(dy, (0, 1, 0, 0))

        energy = (dx + dy).mean(dim=1, keepdim=True)
        normalizer = energy.mean(dim=(2, 3), keepdim=True) + 1e-6
        return energy / normalizer

    @staticmethod
    def _semantic_energy(x):
        energy = torch.mean(torch.abs(x), dim=1, keepdim=True)
        normalizer = energy.mean(dim=(2, 3), keepdim=True) + 1e-6
        return energy / normalizer

    def _route(self, edge_map, semantic_map, state, index):
        route = (
            self.edge_mix[index] * edge_map
            + self.semantic_mix[index] * semantic_map
        )

        if state is not None:
            state_scalar = torch.sigmoid(
                state.mean(dim=1)
            ).view(-1, 1, 1, 1)
            route = route + self.state_mix[index] * state_scalar

        return torch.sigmoid(route)

    def forward(self, s1, s2, s3, s4, states_s2=None, states_s3=None):
        # 输入由 NHWC 转成 NCHW
        s1, s2, s3, s4 = [
            feature.permute(0, 3, 1, 2).contiguous()
            for feature in (s1, s2, s3, s4)
        ]

        # 自顶向下：S4 -> S3 -> S2，传递语义信息
        p4 = F.interpolate(
            self.td_proj4_3(s4),
            size=s3.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        route3 = self._route(
            self._edge_energy(s3),
            self._semantic_energy(p4),
            states_s3,
            0,
        )
        s3_td = s3 + self.weight_td[0] * route3 * p4

        p3 = F.interpolate(
            self.td_proj3_2(s3_td),
            size=s2.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        route2 = self._route(
            self._edge_energy(s2),
            self._semantic_energy(p3),
            states_s2,
            1,
        )
        s2_td = s2 + self.weight_td[1] * route2 * p3

        # 自底向上：S1 -> S2、S2 -> S3，补充局部细节
        high1 = self._highpass(s1)
        high2 = self._highpass(s2)

        detail2 = self.bu_proj1_2(high1)
        detail3 = self.bu_proj2_3(high2)

        route_bu2 = self._route(
            self._edge_energy(s2),
            self._semantic_energy(detail2),
            states_s2,
            1,
        )
        route_bu3 = self._route(
            self._edge_energy(s3),
            self._semantic_energy(detail3),
            states_s3,
            0,
        )

        s2_out = s2_td + self.weight_bu[0] * route_bu2 * detail2
        s3_out = s3_td + self.weight_bu[1] * route_bu3 * detail3

        # 转回 NHWC，供解码器使用
        return [
            feature.permute(0, 2, 3, 1).contiguous()
            for feature in (s1, s2_out, s3_out, s4)
        ]