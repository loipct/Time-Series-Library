import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted, PositionalEmbedding
import numpy as np


# =====================================================================
# 1. TIMEXER COMPONENTS (FlattenHead, EnEmbedding, Encoder, EncoderLayer)
# =====================================================================

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class EnEmbedding(nn.Module):
    def __init__(self, n_vars, d_model, patch_len, dropout):
        super(EnEmbedding, self).__init__()
        self.patch_len = patch_len
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n_vars = x.shape[1]
        glb = self.glb_token.repeat((x.shape[0], 1, 1, 1))

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        x = torch.reshape(x, (-1, n_vars, x.shape[-2], x.shape[-1]))
        x = torch.cat([x, glb], dim=2)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        return self.dropout(x), n_vars


class Encoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        B, L, D = cross.shape
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
            tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        x_glb_ori = x[:, -1, :].unsqueeze(1)
        x_glb = torch.reshape(x_glb_ori, (B, -1, D))
        x_glb_attn = self.dropout(self.cross_attention(
            x_glb, cross, cross,
            attn_mask=cross_mask,
            tau=tau, delta=delta
        )[0])
        x_glb_attn = torch.reshape(x_glb_attn,
                                   (x_glb_attn.shape[0] * x_glb_attn.shape[1], x_glb_attn.shape[2])).unsqueeze(1)
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        y = x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)

class TrendMLP(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        n_vars,                       # Đổi từ enc_in -> n_vars (1 nếu MS, enc_in nếu M/S)
        hidden_dim=256,
        channel_mixing=False,
        use_time_features=True,
        use_future_cal=True,
        calendar_feature_dim=2,
        time_dropout=0.0005,
        channel_dropout=0.0005,
    ):
        super().__init__()
        self.channel_mixing = channel_mixing and (n_vars > 1) # Tự tắt nếu chỉ có 1 biến (CI / MS / S)
        self.use_time = use_time_features
        self.use_future_cal = use_future_cal

        # 1. Direct Linear Skip (CI: dùng chung trọng số cho mọi kênh)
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

        # 4. Cross-channel Mixing (chỉ chạy khi M và bật channel_mixing)
        if self.channel_mixing:
            self.channel_norm = nn.LayerNorm(n_vars)
            self.channel_mlp = nn.Sequential(
                nn.Linear(n_vars, n_vars * 2),
                nn.ReLU(),
                nn.Dropout(channel_dropout),
                nn.Linear(n_vars * 2, n_vars),
            )

    def forward(self, x, cal_feat=None, future_cal_feat=None):
        # x: [B, seq_len, n_vars] (n_vars = 1 khi MS)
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
# 3. FULL TIMEXER MODEL WITH TREND BRANCH
# =====================================================================

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.patch_num = int(configs.seq_len // configs.patch_len)
        self.n_vars = 1 if configs.features == 'MS' else configs.enc_in
        
        self.revin_mode = getattr(configs, "revin_mode", "preRevIN")
        if self.revin_mode not in ["preRevIN", "onlyRevINTrend"]:
            raise ValueError(f"Unsupported revin_mode: {self.revin_mode}. Choose from ['preRevIN', 'onlyRevINTrend']")

        self.use_time_features = getattr(configs, "use_time_features", True)
        self.use_trend_time = self.use_time_features and getattr(configs, "use_trend_time", True)
        self.use_future_cal = getattr(configs, "use_future_cal", True)
        self.trend_time_idx = getattr(configs, "trend_time_idx", [1, 2])
        trend_dim = len(self.trend_time_idx)

        # 1. Series Decomposition
        self.decomp = SeriesDecomp(getattr(configs, "moving_avg", 25))

        # 2. Trend Branch (TrendMLP) -> Truyền thêm features=self.features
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

        # 3. Seasonal Branch (TimeXer Backbone)
        self.en_embedding = EnEmbedding(self.n_vars, configs.d_model, self.patch_len, configs.dropout)
        self.ex_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.head_nf = configs.d_model * (self.patch_num + 1)
        self.head = FlattenHead(self.n_vars, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)

        print("\n" + "=" * 55)
        print(">> MODEL CONFIGURATIONS (DeTimeXer + TrendMLP):")
        print(f" - Task Name       : {self.task_name}")
        print(f" - Features Mode   : {self.features}")
        print(f" - Patch Length    : {self.patch_len}")
        print(f" - Sequence / Pred : {self.seq_len} -> {self.pred_len}")
        print(f" - RevIN Mode      : {self.revin_mode}")
        print(f" - Seasonal Branch : TimeXer Backbone")
        print(f" - Use Trend Time  : {self.use_trend_time} (Indices: {self.trend_time_idx})")
        print(f" - Trend Branch    : TrendMLP + Calendar Features")
        print("=" * 55 + "\n")

    def _norm(self, x):
        epsilon = 1e-5
        mean = x.mean(dim=1, keepdim=True).detach()
        std = torch.sqrt(torch.var(x - mean, dim=1, keepdim=True, unbiased=False) + epsilon).detach()
        return (x - mean) / std, mean, std

    def _seasonal_backbone(self, seasonal, x_mark_enc):
        if self.features == 'MS':
            en_embed, n_vars = self.en_embedding(seasonal[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
            ex_embed = self.ex_embedding(seasonal[:, :, :-1], x_mark_enc)
        else:
            en_embed, n_vars = self.en_embedding(seasonal.permute(0, 2, 1))
            ex_embed = self.ex_embedding(seasonal, x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)  # [B, pred_len, 1] nếu MS, [B, pred_len, N] nếu M/S
        return dec_out

    def forecast_full(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        cal_feat, future_cal_feat = None, None
        seasonal_marks = x_mark_enc if self.use_time_features else None
        if self.use_trend_time:
            if x_mark_enc is not None:
                cal_feat = x_mark_enc[:, :, self.trend_time_idx]
            if self.use_future_cal and x_mark_dec is not None:
                future_cal_feat = x_mark_dec[:, -self.pred_len:, self.trend_time_idx]

        if self.revin_mode == "preRevIN":
            x_norm, mean, std = self._norm(x_enc)
            seasonal_part, trend_part = self.decomp(x_norm)
            
            seasonal_out = self._seasonal_backbone(seasonal_part, seasonal_marks)
            
            # Chỉ lấy biến mục tiêu cho nhánh Trend CI khi MS
            if self.features == 'MS':
                trend_part = trend_part[:, :, -1:]
                mean = mean[:, :, -1:]
                std = std[:, :, -1:]

            trend_out = self.trend_module(trend_part, cal_feat=cal_feat, future_cal_feat=future_cal_feat)
            
            dec_out = (seasonal_out + trend_out) * std + mean
            return dec_out

        elif self.revin_mode == "onlyRevINTrend":
            seasonal_part, trend_part = self.decomp(x_enc)
            
            # Chỉ lấy biến mục tiêu cho nhánh Trend CI khi MS
            if self.features == 'MS':
                trend_in = trend_part[:, :, -1:]
            else:
                trend_in = trend_part

            trend_norm, mean, std = self._norm(trend_in)
            trend_out = self.trend_module(trend_norm, cal_feat=cal_feat, future_cal_feat=future_cal_feat) * std + mean
            
            seasonal_out = self._seasonal_backbone(seasonal_part, seasonal_marks)
            
            dec_out = seasonal_out + trend_out
            return dec_out
        
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            dec_out = self.forecast_full(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, pred_len, 1] với MS hoặc [B, pred_len, N] với M/S
        return None