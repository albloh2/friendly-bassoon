"""Part 3 student-editable architecture. Keep FixedEncoder untouched and active once."""
import torch
from torch import nn
from fixed_models import FixedEncoder

class ADLImprovedModel(nn.Module):
    """Starting point: same behaviour as Part 2; extend allowed modules only."""
    def __init__(self):
        super().__init__()
        self.pre_encoder=nn.Identity()        # may modify; must return [B,3,224,224]
        self.encoder=FixedEncoder()            # DO NOT MODIFY or replace
        self.post_encoder=nn.Identity()       # may add lightweight convolution modules
        self.pool=nn.AdaptiveAvgPool2d((1,1)) # may modify, keep head dimensions consistent
        self.category_head=nn.Sequential(nn.Linear(256,256),nn.ReLU(inplace=True),
                                         nn.Dropout(0.5),nn.Linear(256,8))
        self.attribute_head=nn.Sequential(nn.Linear(256,256),nn.ReLU(inplace=True),
                                          nn.Dropout(0.5),nn.Linear(256,10))
    def forward(self,x):
        x=self.pre_encoder(x)
        z=self.encoder(x)
        z=self.post_encoder(z)
        z=self.pool(z).flatten(1)
        return self.category_head(z),self.attribute_head(z)
