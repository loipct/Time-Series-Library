import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np


# =====================================================================
# 1. TREND MLP & SERIES DECOMPOSITION (CI SUPPORT FOR MS)
# =====================================================================

class TrendMLP(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        n_vars,
        hidden_dim=256,
        channel_mixing=False,
        use_time_features=True,
        use_future_cal=True,
        calendar_feature_dim=2,
        time_dropout=0.0005,
        channel_dropout=0.0005,
    ):
        super().__init__()
        self.channel_mixing = channel_mixing and (n_vars > 1)
        self.use_time = use_time_features
        self.use_future_cal = use_future_cal

        # 1. Direct Linear Skip: Xương sống ngoại suy độ dốc xu hướng (CI)
        self.linear_trend = nn.Linear(seq_len, pred_len)

        # 2. Non-linear Refinement (CI)
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.ReLU(),
            nn.Dropout(time_dropout),
            nn.Linear(hidden_dim, pred_len),
        )

        # 3. Calendar Conditioning
        if self.use_time:
            self.cal_scale = nn.Parameter(torch.zeros(1))
            self.cal_channel = nn.Linear(calendar_feature_dim, n_vars)
            if not self.use_future_cal:
                self.cal_time = nn.Linear(seq_len, pred_len)

        # 4. Cross-channel Mixing (chỉ kích hoạt khi M và bật channel_mixing)
        if self.channel_mixing:
            self.channel_norm = nn.LayerNorm(n_vars)
            self.channel_mlp = nn.Sequential(
                nn.Linear(n_vars, n_vars * 2),
                nn.ReLU(),
                nn.Dropout(channel_dropout),
                nn.Linear(n_vars * 2, n_vars),
            )

    def forward(self, x, cal_feat=None, future_cal_feat=None):
        # x: [B, seq_len, n_vars]
        x_trans = x.transpose(1, 2)  # [B, n_vars, seq_len]
        out = self.time_mlp(x_trans) + self.linear_trend(x_trans)
        out = out.transpose(1, 2)    # [B, pred_len, n_vars]

        if self.use_time:
            cal = None
            if self.use_future_cal and future_cal_feat is not None:
                cal = self.cal_channel(future_cal_feat)
            elif cal_feat is not None and hasattr(self, 'cal_time'):
                cal_t = self.cal_time(cal_feat.transpose(1, 2)).transpose(1, 2)
                cal = self.cal_channel(cal_t)

            if cal is not None:
                out = out + self.cal_scale * cal

        if self.channel_mixing:
            out = out + self.channel_mlp(self.channel_norm(out))

        return out


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        self.k = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad_l = (self.k - 1) // 2
        pad_r = self.k - 1 - pad_l
        x_pad = torch.cat([x[:, :1].expand(-1, pad_l, -1), x, x[:, -1:].expand(-1, pad_r, -1)], dim=1)
        trend = self.avg(x_pad.transpose(1, 2)).transpose(1, 2)
        return x - trend, trend


# =====================================================================
# 2. iTRANSFORMER + TRENDMLP MODEL
# =====================================================================

class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    Enhanced with Series Decomposition & TrendMLP (CI for MS)
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.features = getattr(configs, "features", "M")
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_vars = 1 if self.features == 'MS' else configs.enc_in

        # Embedding
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # Decoder & Trend Branch for Forecasting
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

            # RevIN mode selection: 'preRevIN' or 'onlyRevINTrend'
            self.revin_mode = getattr(configs, "revin_mode", "preRevIN")
            if self.revin_mode not in ["preRevIN", "onlyRevINTrend"]:
                raise ValueError(f"Unsupported revin_mode: {self.revin_mode}. Choose from ['preRevIN', 'onlyRevINTrend']")

            master_time = getattr(configs, "use_time_features", True)
            self.use_trend_time = master_time and getattr(configs, "use_trend_time", True)
            self.use_future_cal = getattr(configs, "use_future_cal", True)
            self.trend_time_idx = getattr(configs, "trend_time_idx", [1, 2])
            trend_dim = len(self.trend_time_idx)

            # 1. Series Decomposition
            self.decomp = SeriesDecomp(getattr(configs, "moving_avg", 25))

            # 2. Trend Branch (TrendMLP - Channel Independent)
            self.trend_module = TrendMLP(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                n_vars=self.n_vars,  # = 1 nếu MS, = enc_in nếu M/S
                hidden_dim=getattr(configs, "trend_hidden", configs.d_model),
                channel_mixing=getattr(configs, "trend_channel_mixing", False),
                use_time_features=self.use_trend_time,
                use_future_cal=self.use_future_cal,
                calendar_feature_dim=trend_dim,
                time_dropout=configs.dropout,
                channel_dropout=configs.dropout
            )

            print("\n" + "=" * 55)
            print(">> MODEL CONFIGURATIONS (iTransformer + TrendMLP):")
            print(f" - Task Name       : {self.task_name}")
            print(f" - Features Mode   : {self.features} (Trend n_vars: {self.n_vars})")
            print(f" - Sequence / Pred : {self.seq_len} -> {self.pred_len}")
            print(f" - RevIN Mode      : {self.revin_mode}")
            print(f" - Seasonal Branch : iTransformer Backbone")
            print(f" - Use Trend Time  : {self.use_trend_time} (Indices: {self.trend_time_idx})")
            print(f" - Trend Branch    : TrendMLP (CI) + Calendar Features")
            print("=" * 55 + "\n")

        if self.task_name == 'imputation':
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        if self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)

    def _norm(self, x):
        means = x.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x - means, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        return (x - means) / stdev, means, stdev

    def _seasonal_backbone(self, seasonal, x_mark_enc):
        _, _, N = seasonal.shape

        # Embedding & Multivariate Attention
        enc_out = self.enc_embedding(seasonal, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        # Nếu là MS: chỉ lấy dự báo biến mục tiêu (cột cuối) sau khi đã tương tác đa biến
        if self.features == 'MS':
            dec_out = dec_out[:, :, -1:]

        return dec_out

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        cal_feat, future_cal_feat = None, None
        if self.use_trend_time:
            if x_mark_enc is not None:
                cal_feat = x_mark_enc[:, :, self.trend_time_idx]
            if self.use_future_cal and x_mark_dec is not None:
                future_cal_feat = x_mark_dec[:, -self.pred_len:, self.trend_time_idx]

        if self.revin_mode == "preRevIN":
            # Normalization from Non-stationary Transformer
            x_norm, means, stdev = self._norm(x_enc)
            seasonal_part, trend_part = self.decomp(x_norm)

            seasonal_out = self._seasonal_backbone(seasonal_part, x_mark_enc)

            if self.features == 'MS':
                trend_part = trend_part[:, :, -1:]
                means = means[:, :, -1:]
                stdev = stdev[:, :, -1:]

            trend_out = self.trend_module(trend_part, cal_feat=cal_feat, future_cal_feat=future_cal_feat)

            # De-Normalization
            dec_out = (seasonal_out + trend_out) * stdev + means
            return dec_out

        elif self.revin_mode == "onlyRevINTrend":
            seasonal_part, trend_part = self.decomp(x_enc)

            trend_in = trend_part[:, :, -1:] if self.features == 'MS' else trend_part
            trend_norm, means, stdev = self._norm(trend_in)
            trend_out = self.trend_module(trend_norm, cal_feat=cal_feat, future_cal_feat=future_cal_feat) * stdev + means

            seasonal_out = self._seasonal_backbone(seasonal_part, x_mark_enc)

            dec_out = seasonal_out + trend_out
            return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # Output
        output = self.act(enc_out)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)  # (batch_size, c_in * d_model)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D] or [B, L, 1] for MS
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None