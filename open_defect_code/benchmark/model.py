import torch, torch.nn as nn, torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class OpenNet(nn.Module):
    """Small U-Net: 9 conv layers, outputs one logit per pixel (48x48 = 2304 classes)."""

    def __init__(self, w=(32, 64, 128)):
        super().__init__()
        a, b, c = w
        self.e1 = nn.Sequential(block(1, a), block(a, a))          # 48x48
        self.e2 = nn.Sequential(block(a, b), block(b, b))          # 24x24
        self.e3 = nn.Sequential(block(b, c), block(c, c))          # 12x12
        self.d2 = block(c + b, b)                                  # 24x24
        self.d1 = block(b + a, a)                                  # 48x48
        self.head = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        y = self.d2(torch.cat([F.interpolate(x3, scale_factor=2), x2], 1))
        y = self.d1(torch.cat([F.interpolate(y, scale_factor=2), x1], 1))
        return self.head(y).flatten(1)                             # (N, 2304) logits


if __name__ == '__main__':
    import time
    torch.set_num_threads(2)
    for w in [(32, 64, 128), (24, 48, 96)]:
        m = OpenNet(w)
        print(w, 'params', sum(p.numel() for p in m.parameters()),
              'conv layers', sum(isinstance(l, nn.Conv2d) for l in m.modules()))
        opt = torch.optim.Adam(m.parameters())
        x = torch.randn(128, 1, 48, 48); t = torch.randint(0, 2304, (128,))
        for i in range(4):
            if i == 1: t0 = time.time()
            loss = F.cross_entropy(m(x), t); opt.zero_grad(); loss.backward(); opt.step()
        print('train img/s', 3 * 128 / (time.time() - t0))
