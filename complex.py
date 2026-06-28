import torch
import torch.nn as nn
from torch.nn import Module, Parameter, init
from torch.nn import Conv2d, Linear, BatchNorm1d, BatchNorm2d
from torch.nn import ConvTranspose2d
from complexFunctions import complex_dropout, complex_dropout2d


import torch
import torch.nn as nn
from torch.nn import Module, Conv2d, ConvTranspose2d, Linear


def apply_complex(fr, fi, x, dim=1):
    n = x.size(dim)
    xr, xi = x.split(n // 2, dim=dim)

    yr = fr(xr) - fi(xi)
    yi = fr(xi) + fi(xr)
    return yr, yi


class ComplexConv2d(Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__()

        assert in_channels % 2 == 0
        assert out_channels % 2 == 0

        in_c = in_channels // 2
        out_c = out_channels // 2

        # biasは自前で足す。conv_r/conv_iのbiasを使うと複素バイアスが少し変になる
        self.conv_r = Conv2d(
            in_c, out_c, kernel_size, stride, padding, dilation, groups, bias=False
        )
        self.conv_i = Conv2d(
            in_c, out_c, kernel_size, stride, padding, dilation, groups, bias=False
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias = None

    def forward(self, x):
        yr, yi = apply_complex(self.conv_r, self.conv_i, x, dim=1)
        out = torch.cat([yr, yi], dim=1)

        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)

        return out


class ComplexConvTranspose2d(Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=0,
        output_padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__()

        assert in_channels % 2 == 0
        assert out_channels % 2 == 0

        in_c = in_channels // 2
        out_c = out_channels // 2

        self.deconv_r = ConvTranspose2d(
            in_c,
            out_c,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias=False,
            dilation=dilation,
        )
        self.deconv_i = ConvTranspose2d(
            in_c,
            out_c,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias=False,
            dilation=dilation,
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias = None

    def forward(self, x):
        yr, yi = apply_complex(self.deconv_r, self.deconv_i, x, dim=1)
        out = torch.cat([yr, yi], dim=1)

        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)

        return out

class ComplexDropout2d(Module):
    def __init__(self,p=0.5):
        super(ComplexDropout2d,self).__init__()
        self.p = p

    def forward(self,input):
        if self.training:
            return complex_dropout2d(input,self.p)
        else:
            return input
        
class ComplexConv2d(Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding = 0, dilation=1, groups=1, bias=True):
        super(ComplexConv2d, self).__init__()

        in_c = in_channels // 2
        out_c = out_channels // 2
        self.conv_r = Conv2d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_i = Conv2d(in_c, out_c, kernel_size, stride, padding, dilation, groups, bias)
        
    def forward(self,input):    
        return torch.cat((apply_complex(self.conv_r, self.conv_i, input, dim=1)), dim=1)
    

class ComplexLinear(Module):

    def __init__(self, in_features, out_features):
        super(ComplexLinear, self).__init__()
        in_f = in_features // 2
        out_f = out_features // 2
        self.fc_r = Linear(in_f, out_f)
        self.fc_i = Linear(in_f, out_f)

    def forward(self, input):
        return torch.cat((apply_complex(self.fc_r, self.fc_i, input, dim = -1)), dim=-1)
        

#ぼつ
"""
class ComplexLinearLayernorm(Module):

    def __init__(self, in_features, out_features):
        super(ComplexLinearLayernorm, self).__init__()
        in_f = in_features // 2
        out_f = out_features // 2
        self.fc_r = Linear(in_f, out_f)
        self.fc_i = Linear(in_f, out_f)
        self.ln_r = nn.LayerNorm(out_f)
        self.ln_i = nn.LayerNorm(out_f)
        
    def forward(self, input):
        xr, xi = apply_complex(self.fc_r, self.fc_i, input, dim = -1)
        yr = self.ln_r(xr)
        yi = self.ln_i(xi)
        
        out = torch.cat([yr, yi], dim=-1)
        return out
"""
