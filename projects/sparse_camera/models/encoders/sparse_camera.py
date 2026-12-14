"""Fixed-shape image features and sparse projection for six cameras."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet34, resnet50, resnet101

BACKBONES = {18: resnet18, 34: resnet34, 50: resnet50, 101: resnet101}


class CameraEncoder(nn.Module):
    """Six views share a ResNet and two 128-channel feature levels."""

    def __init__(self, depth=50, weights=None):
        super().__init__()
        pretrained = weights == "IMAGENET1K_V1"
        net = BACKBONES[depth](weights=weights if pretrained else None)
        if weights is not None and not pretrained:
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3, self.layer4 = net.layer2, net.layer3, net.layer4
        expansion = net.layer4[-1].expansion
        self.lateral = nn.ModuleList(nn.Conv2d(c * expansion, 128, 1) for c in (128, 256, 512))

    def forward(self, images):
        c3 = self.layer2(self.stem(images))
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p4 = self.lateral[1](c4) + F.interpolate(self.lateral[2](c5), scale_factor=2, mode="nearest")
        p3 = self.lateral[0](c3) + F.interpolate(p4, scale_factor=2, mode="nearest")
        return p3, p4


class ProjectAndSample(nn.Module):
    """Inputs include homogeneous 3D points and projection matrices in image-edge pixels."""

    def __init__(self, image_size=(256, 704)):
        super().__init__()
        self.register_buffer("extent", torch.tensor(image_size[::-1], dtype=torch.float32), persistent=False)

    def forward(self, image, projection, points, logits):
        queries, samples = points.shape[:2]
        # Keep the projective dot products in FP32 during mixed-precision training.
        with torch.autocast(image.device.type, enabled=False):
            coords = torch.matmul(points.float().reshape(-1, 4), projection.float().transpose(1, 2))
            coords = coords.reshape(6, queries, samples, 3)
        z = coords[..., 2]
        # Avoid division by a near-zero or negative depth even for masked points.
        in_front = z > 1e-5
        depth = torch.where(in_front, z, torch.ones_like(z))
        uv = coords[..., :2] / depth.unsqueeze(-1) / self.extent
        valid = in_front & (uv[..., 0] >= 0) & (uv[..., 0] < 1) & (uv[..., 1] >= 0) & (uv[..., 1] < 1)
        grid = torch.where(valid.unsqueeze(-1), uv * 2 - 1, torch.zeros_like(uv))
        sampled = F.grid_sample(image, grid, align_corners=False)
        masked = torch.where(valid, logits, torch.full_like(logits, -10000.0))
        weights = masked.permute(1, 0, 2).reshape(queries, -1).softmax(-1)
        weights = weights.reshape(queries, 6, samples).permute(1, 0, 2) * valid.float()
        return (sampled * weights.unsqueeze(1)).sum((0, 3)).transpose(0, 1)


class QueryAttention(nn.Module):
    """One 4-head attention operation over a fixed number of query groups."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(128, 384)
        self.out = nn.Linear(128, 128)
        self.norm = nn.LayerNorm(128)

    def forward(self, x):
        groups, length, dim = x.shape
        q, k, v = self.qkv(x).reshape(groups, length, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-1, -2)) * 32**-0.5).softmax(-1)
        y = (weights @ v).transpose(1, 2).reshape(groups, length, dim)
        return self.norm(x + self.out(y))
