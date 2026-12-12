"""Instructor-defined, immutable 26S2 ADL architectures for Parts 1-2."""
import torch
from torch import nn

CLASSES = ('Blouse','Cardigan','Dress','Hoodie','Jacket/Blazer','Skirt','Sweater','Tee')
ATTRIBUTES = ('print','floral','lace','knit','striped','sleeveless','long_sleeve','graphic','collar','v_neck')

def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in,c_out,3,padding=1,bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out,c_out,3,padding=1,bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))

class FixedEncoder(nn.Module):
    """Exactly the five original CNN convolutional blocks; feature map is [B,256,7,7]."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3,32),conv_block(32,64),conv_block(64,128),
            conv_block(128,256),conv_block(256,256))
    def forward(self,x):
        return self.features(x)

class ADLCategoryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_encoder=nn.Identity()
        self.encoder=FixedEncoder()
        self.post_encoder=nn.Identity()
        self.pool=nn.AdaptiveAvgPool2d((1,1))
        self.category_head=nn.Sequential(
            nn.Linear(256,256),nn.ReLU(inplace=True),nn.Dropout(0.5),nn.Linear(256,8))
    def forward(self,x):
        z=self.pool(self.post_encoder(self.encoder(self.pre_encoder(x)))).flatten(1)
        return self.category_head(z)

class ADLStudentModel(nn.Module):
    """Fixed Part 2 dual head; students may change training, not this architecture."""
    def __init__(self):
        super().__init__()
        self.pre_encoder=nn.Identity()
        self.encoder=FixedEncoder()
        self.post_encoder=nn.Identity()
        self.pool=nn.AdaptiveAvgPool2d((1,1))
        self.category_head=nn.Sequential(
            nn.Linear(256,256),nn.ReLU(inplace=True),nn.Dropout(0.5),nn.Linear(256,8))
        self.attribute_head=nn.Sequential(
            nn.Linear(256,256),nn.ReLU(inplace=True),nn.Dropout(0.5),nn.Linear(256,10))
    def forward(self,x):
        z=self.pool(self.post_encoder(self.encoder(self.pre_encoder(x)))).flatten(1)
        return self.category_head(z),self.attribute_head(z)
