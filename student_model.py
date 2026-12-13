"""Part 3 student-editable architecture. Keep FixedEncoder untouched and active once.

Improvements over the Part 2 dual-head model (all in permitted components only):
  * post_encoder: a lightweight residual 3x3 refinement block (256->256, BN, ReLU)
    that re-mixes the frozen-topology encoder features on the 7x7 map.
  * pool: global average + global max pooling concatenated ([B,512]) so that
    small, localised attribute evidence (collar, v_neck, graphic) is not washed
    out by averaging alone.
  * heads: BatchNorm + widened input (512) with the same 256-unit hidden layer
    and dropout; outputs remain [B,8] category and [B,10] attribute logits.
The instructor FixedEncoder is instantiated unchanged and called exactly once.
"""
import torch
from torch import nn
from fixed_models import FixedEncoder


class ResidualRefine(nn.Module):
    """One lightweight 3x3 conv + BN with a residual connection and ReLU."""
    def __init__(self, channels=256):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, z):
        return self.act(z + self.bn(self.conv(z)))


class AvgMaxPool2d(nn.Module):
    """Concatenate global average and global max pooling -> [B, 2*C]."""
    def forward(self, z):
        a = nn.functional.adaptive_avg_pool2d(z, 1).flatten(1)
        m = nn.functional.adaptive_max_pool2d(z, 1).flatten(1)
        return torch.cat([a, m], dim=1)


def make_head(in_dim, out_dim, dropout=0.5, use_bn=True):
    layers = [nn.Linear(in_dim, 256)]
    if use_bn:
        layers.append(nn.BatchNorm1d(256))
    layers += [nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, out_dim)]
    return nn.Sequential(*layers)


class ADLImprovedModel(nn.Module):
    """Permitted-component improvements; FixedEncoder remains the only backbone.

    Constructor flags exist so ablations can be trained from the same class:
      refine   - add the residual post-encoder refinement block
      pool     - 'avg' (original GAP) or 'avgmax' (concatenated GAP+GMP)
      head_bn  - BatchNorm1d inside the heads
      dropout  - head dropout probability
    Defaults correspond to the final selected design.
    """
    def __init__(self, refine=True, pool='avgmax', head_bn=True, dropout=0.5):
        super().__init__()
        self.pre_encoder = nn.Identity()          # returns [B,3,224,224] unchanged
        self.encoder = FixedEncoder()             # DO NOT MODIFY or replace
        self.post_encoder = ResidualRefine(256) if refine else nn.Identity()
        self.pool = AvgMaxPool2d() if pool == 'avgmax' else nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = 512 if pool == 'avgmax' else 256
        self.category_head = make_head(feat_dim, 8, dropout, head_bn)
        self.attribute_head = make_head(feat_dim, 10, dropout, head_bn)

    def forward(self, x):
        x = self.pre_encoder(x)
        z = self.encoder(x)
        z = self.post_encoder(z)
        z = self.pool(z).flatten(1)
        return self.category_head(z), self.attribute_head(z)
