from typing import Sequence, Union
import logging
import torch
import torch.nn as nn

from monai.networks.layers.factories import Conv
from monai.networks.nets.basic_unet import Down, TwoConv, UpCat
from monai.utils import ensure_tuple_rep


class ChannelSELayer(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(channels // reduction, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SpatialSELayer(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.sigmoid(self.conv(x))
        return x * y


class SCSEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.cse = ChannelSELayer(channels, reduction=reduction)
        self.sse = SpatialSELayer(channels)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cse_out = self.cse(x)
        sse_out = self.sse(x)
        alpha = torch.sigmoid(self.alpha)
        return x + alpha * cse_out + (1 - alpha) * sse_out


class MTUNetPlusPlusSCSE(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        n_classes: int = 3,
        features: Sequence[int] = (24, 48, 96, 192, 384, 24),
        deep_supervision: bool = True,
        act: Union[str, tuple] = ("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
        norm: Union[str, tuple] = ("instance", {"affine": True}),
        bias: bool = True,
        dropout: Union[float, tuple] = 0.0,
        upsample: str = "deconv",
        scse_reduction: int = 16,
    ):
        super().__init__()

        spatial_dims = 2
        self.deep_supervision = deep_supervision
        self.supports_s2s2 = True
        self.n_classes = 1 if n_classes == 2 else n_classes

        fea = ensure_tuple_rep(features, 6)
        logging.info(f"MTUNetPlusPlusSCSE features: {fea}.")

        self.conv_0_0 = TwoConv(spatial_dims, in_channels, fea[0], act, norm, bias, dropout)
        self.conv_1_0 = Down(spatial_dims, fea[0], fea[1], act, norm, bias, dropout)
        self.conv_2_0 = Down(spatial_dims, fea[1], fea[2], act, norm, bias, dropout)
        self.conv_3_0 = Down(spatial_dims, fea[2], fea[3], act, norm, bias, dropout)
        self.conv_4_0 = Down(spatial_dims, fea[3], fea[4], act, norm, bias, dropout)

        self.upcat_0_1 = UpCat(
            spatial_dims, fea[1], fea[0], fea[0], act, norm, bias, dropout, upsample, halves=False
        )
        self.upcat_1_1 = UpCat(spatial_dims, fea[2], fea[1], fea[1], act, norm, bias, dropout, upsample)
        self.upcat_2_1 = UpCat(spatial_dims, fea[3], fea[2], fea[2], act, norm, bias, dropout, upsample)
        self.upcat_3_1 = UpCat(spatial_dims, fea[4], fea[3], fea[3], act, norm, bias, dropout, upsample)

        self.upcat_0_2 = UpCat(
            spatial_dims, fea[1], fea[0] * 2, fea[0], act, norm, bias, dropout, upsample, halves=False
        )
        self.upcat_1_2 = UpCat(spatial_dims, fea[2], fea[1] * 2, fea[1], act, norm, bias, dropout, upsample)
        self.upcat_2_2 = UpCat(spatial_dims, fea[3], fea[2] * 2, fea[2], act, norm, bias, dropout, upsample)

        self.upcat_0_3 = UpCat(
            spatial_dims, fea[1], fea[0] * 3, fea[0], act, norm, bias, dropout, upsample, halves=False
        )
        self.upcat_1_3 = UpCat(spatial_dims, fea[2], fea[1] * 3, fea[1], act, norm, bias, dropout, upsample)

        self.upcat_0_4 = UpCat(
            spatial_dims, fea[1], fea[0] * 4, fea[5], act, norm, bias, dropout, upsample, halves=False
        )

        # scSE blocks only on the final output path (deepest decoder column).
        self.scse_3_1 = SCSEBlock(fea[3], reduction=scse_reduction)
        self.scse_2_2 = SCSEBlock(fea[2], reduction=scse_reduction)
        self.scse_1_3 = SCSEBlock(fea[1], reduction=scse_reduction)
        self.scse_0_4 = SCSEBlock(fea[5], reduction=scse_reduction)

        self.final_conv_0_1 = Conv["conv", spatial_dims](fea[0], out_channels, kernel_size=1)
        self.final_conv_0_2 = Conv["conv", spatial_dims](fea[0], out_channels, kernel_size=1)
        self.final_conv_0_3 = Conv["conv", spatial_dims](fea[0], out_channels, kernel_size=1)
        self.final_conv_0_4 = Conv["conv", spatial_dims](fea[5], out_channels, kernel_size=1)

        self.process_level_3_enc = Down(spatial_dims, fea[3], fea[4], act, norm, bias, dropout)
        self.process_level_3_dec = Down(spatial_dims, fea[3], fea[4], act, norm, bias, dropout)
        self.classifier = nn.Sequential(
            TwoConv(spatial_dims, fea[4] * 3, 512, act, norm, bias, dropout),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, self.n_classes),
        )

    def forward(self, x: torch.Tensor, return_features: bool = False):
        x_0_0 = self.conv_0_0(x)
        x_1_0 = self.conv_1_0(x_0_0)
        x_0_1 = self.upcat_0_1(x_1_0, x_0_0)

        x_2_0 = self.conv_2_0(x_1_0)
        x_1_1 = self.upcat_1_1(x_2_0, x_1_0)
        x_0_2 = self.upcat_0_2(x_1_1, torch.cat([x_0_0, x_0_1], dim=1))

        x_3_0 = self.conv_3_0(x_2_0)
        x_2_1 = self.upcat_2_1(x_3_0, x_2_0)
        x_1_2 = self.upcat_1_2(x_2_1, torch.cat([x_1_0, x_1_1], dim=1))
        x_0_3 = self.upcat_0_3(x_1_2, torch.cat([x_0_0, x_0_1, x_0_2], dim=1))

        x_4_0 = self.conv_4_0(x_3_0)
        x_3_1 = self.scse_3_1(self.upcat_3_1(x_4_0, x_3_0))
        x_2_2 = self.scse_2_2(self.upcat_2_2(x_3_1, torch.cat([x_2_0, x_2_1], dim=1)))
        x_1_3 = self.scse_1_3(self.upcat_1_3(x_2_2, torch.cat([x_1_0, x_1_1, x_1_2], dim=1)))
        x_0_4 = self.scse_0_4(self.upcat_0_4(x_1_3, torch.cat([x_0_0, x_0_1, x_0_2, x_0_3], dim=1)))

        output_0_1 = self.final_conv_0_1(x_0_1)
        output_0_2 = self.final_conv_0_2(x_0_2)
        output_0_3 = self.final_conv_0_3(x_0_3)
        output_0_4 = self.final_conv_0_4(x_0_4)

        features_extracted = torch.cat(
            [self.process_level_3_enc(x_3_0), x_4_0, self.process_level_3_dec(x_3_1)],
            dim=1,
        )
        predicted_class = self.classifier(features_extracted)

        if self.deep_supervision:
            logits_out = predicted_class
            seg_out = [output_0_1, output_0_2, output_0_3, output_0_4]
        else:
            logits_out = predicted_class
            seg_out = output_0_4

        if return_features:
            encoder_features = {
                'enc_0': x_0_0,
                'enc_1': x_1_0,
                'enc_2': x_2_0,
                'enc_3': x_3_0,
                'enc_4': x_4_0,
            }
            decoder_features = {
                'dec_0_1': x_0_1,
                'dec_0_2': x_0_2,
                'dec_0_3': x_0_3,
                'dec_0_4': x_0_4,
            }
            return logits_out, seg_out, encoder_features, decoder_features

        return logits_out, seg_out


if __name__ == "__main__":
    seq_input = torch.rand(1, 1, 128, 128)
    model = MTUNetPlusPlusSCSE(
        in_channels=1,
        out_channels=1,
        n_classes=2,
        deep_supervision=True,
    )
    logits, segmentation = model(seq_input)
    print(type(logits), type(segmentation))
