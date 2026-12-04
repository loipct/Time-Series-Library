import math
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Embed import PatchEmbedding, PositionalEmbedding
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer

class ChannelNorm(nn.Module):
    def __init__(self, num_channels, num_features, eps=1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels, num_features))
        self.bias = nn.Parameter(torch.zeros(num_channels, num_features))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        if x.dim() == 3:
            B = x.shape[0] // self.num_channels
            w = self.weight.unsqueeze(1).repeat(B, 1, 1)
            b = self.bias.unsqueeze(1).repeat(B, 1, 1)
            return x_norm * w + b

        if x.dim() == 4:
            return x_norm * self.weight.view(1, -1, 1, self.weight.shape[-1]) + self.bias.view(1, -1, 1, self.bias.shape[-1])

        return x_norm * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)

class GroupedChannelNorm(nn.Module):
    """Grouped Channel Normalization (GCN)"""
    def __init__(self, group_ids, num_features, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer('group_ids', torch.tensor(group_ids, dtype=torch.long))
        self.unique_groups = torch.unique(self.group_ids)
        num_groups = len(self.unique_groups)
        self.weight = nn.Parameter(torch.ones(num_groups, num_features))
        self.bias = nn.Parameter(torch.zeros(num_groups, num_features))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        w_mapped = self.weight[self.group_ids]
        b_mapped = self.bias[self.group_ids]
        return x_norm * w_mapped.unsqueeze(0) + b_mapped.unsqueeze(0)

class EncoderLayer_Custom(nn.Module):
    def __init__(
        self,
        self_attention,
        cross_attention,
        d_model,
        d_ff=None,
        dropout=0.1,
        activation="relu",
        use_cross_attn=True,
        n_vars=None,
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.use_cross_attn = use_cross_attn
        self.n_vars = n_vars

        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        if use_cross_attn:
            self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # 1. Intra-variable self-attention
        new_x, _ = self.self_attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=None)
        x = self.norm1(x + self.dropout(new_x))

        # 2. Inter-variable attention (Global Tokens)
        if self.use_cross_attn and self.cross_attention is not None and self.n_vars is not None:
            B = x.shape[0] // self.n_vars
            C, D = self.n_vars, x.shape[-1]

            x_glb_ori = x[:, -1, :].unsqueeze(1)
            x_glb = torch.reshape(x_glb_ori, (B, C, D))

            x_glb_attn, _ = self.cross_attention(x_glb, x_glb, x_glb, attn_mask=None, tau=tau, delta=delta)
            x_glb_attn = torch.reshape(self.dropout(x_glb_attn), (B * C, D)).unsqueeze(1)

            x_glb = self.norm2(x_glb_ori + x_glb_attn)
            x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        # 3. FFN
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y), None

# =====================================================================
# 1. EMBEDDING & DECOMPOSITION
# =====================================================================

class PatchGlobalEmbedding(nn.Module):
    def __init__(
        self,
        n_vars,
        d_model,
        patch_len,
        stride,
        dropout,
        use_time_features=True,
        time_feature_dim=2,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.use_time = use_time_features
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

        if self.use_time:
            self.time_context = nn.Sequential(
                nn.Linear(time_feature_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.time_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, time_features=None):
        B, C, _ = x.shape
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patch_num = x.shape[-2]
        x = x.reshape(B * C, patch_num, self.patch_len)

        x = self.value_embedding(x) + self.position_embedding(x)
        x = x.reshape(B, C, patch_num, -1)

        glb = self.glb_token.expand(B, -1, -1, -1)
        if self.use_time and time_features is not None:
            time_ctx = self.time_context(time_features).mean(dim=1)[:, None, None, :]
            glb = glb + self.time_scale * time_ctx + time_ctx

        x = torch.cat([x, glb], dim=2).reshape(B * C, patch_num + 1, -1)
        return self.dropout(x), C

# =========================================================================
# 2. Module Nhánh Seasonal Đã Nâng Cấp Tích Hợp Patch Downsampling
# =========================================================================
class PatchDownsamplingEmbedding(nn.Module):
    def __init__(
        self,
        n_vars,
        d_model,
        patch_len,
        stride,
        dropout,
        m_patches,  # Số bản vá vĩ mô M (M < N)
        n_heads=8,
        use_time_features=True,
        time_feature_dim=2,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.m_patches = m_patches
        self.use_time = use_time_features

        # Tầng nhúng bản vá mịn P_N (N bản vá)
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)

        # Khởi tạo AttentionLayer dành riêng cho Downsampling (Q=P_M, K=P_N, V=P_N)
        # Tắt mask_flag để M patches nhìn thấy trọn vẹn N patches
        downsample_inner_attn = FullAttention(
            mask_flag=False, attention_dropout=dropout
        )
        self.downsample_attn = AttentionLayer(
            attention=downsample_inner_attn,
            d_model=d_model,
            n_heads=n_heads,
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.downsample_proj = None  # Khởi tạo động theo N

        # Global Token & Time Context
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.dropout = nn.Dropout(dropout)

        if self.use_time:
            self.time_context = nn.Sequential(
                nn.Linear(time_feature_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.time_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, time_features=None):
        B, C, _ = x.shape

        # 1. Cắt bản vá mịn P_N -> N bản vá
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patch_num = x.shape[-2]  # patch_num = N
        x = x.reshape(B * C, patch_num, self.patch_len)

        # P_N shape: [B * C, N, d_model]
        P_N = self.value_embedding(x) + self.position_embedding(x)

        # 2. Nén N -> M patches làm Query P_M
        if (
            self.downsample_proj is None
            or self.downsample_proj.in_features != patch_num
        ):
            self.downsample_proj = nn.Linear(patch_num, self.m_patches).to(P_N.device)

        # P_M shape: [B * C, M, d_model]
        P_M = self.downsample_proj(P_N.transpose(1, 2)).transpose(1, 2)

        # 3. Cross-Attention Downsampling dùng AttentionLayer + FullAttention
        # Q = P_M (chiều M), K = P_N (chiều N), V = P_N (chiều N)
        H_M, _ = self.downsample_attn(
            queries=P_M, keys=P_N, values=P_N, attn_mask=None
        )

        # Residual Connection & LayerNorm -> H_M shape: [B * C, M, d_model]
        H_M = self.layer_norm(P_M + H_M)
        H_M = H_M.reshape(B, C, self.m_patches, -1)

        # 4. Ghép Global Token vào M bản vá vĩ mô -> [B, C, M + 1, d_model]
        glb = self.glb_token.expand(B, -1, -1, -1)
        if self.use_time and time_features is not None:
            time_ctx = (
                self.time_context(time_features).mean(dim=1)[:, None, None, :]
            )
            glb = glb + self.time_scale * time_ctx + time_ctx

        out = torch.cat([H_M, glb], dim=2).reshape(B * C, self.m_patches + 1, -1)
        return self.dropout(out), C


# class PeriodStructured2DEmbedding(nn.Module):
#     """
#     Period-Structured 2D Embedding with True 2D Positional Embedding,
#     Multi-Scale Depthwise Conv with Dilation, Learnable Cycle Aggregation, 
#     Pre-normalization GroupNorm, and Residual Scaling.
    
#     Output: [B*C, P+1, d_model]
#     """
#     def __init__(
#         self,
#         n_vars,
#         d_model,
#         period,
#         seq_len,
#         dropout,
#         use_time_features=True,
#     ):
#         super().__init__()
#         self.period = period
#         self.seq_len = seq_len
#         self.use_time = use_time_features
#         self.d_model = d_model
        
#         # 1. Scalar embedding
#         self.value_embedding = nn.Linear(1, d_model, bias=False)

#         # 2. True 2D Positional Embedding (Phase & Cycle)
#         self.phase_embedding = PositionalEmbedding(d_model)
#         self.cycle_embedding = PositionalEmbedding(d_model)

#         # 3. Multi-Scale Depthwise Conv with Dilation (Nhánh 1: Standard 3x3, Nhánh 2: Dilated 3x3 with dilation=2)
#         half_dim = d_model // 2
#         self.conv_norm = nn.GroupNorm(num_groups=1, num_channels=d_model)
        
#         # Nhánh 1: Tương tác cục bộ gần (kernel 3x3, padding 1, dilation 1)
#         self.conv_local = nn.Conv2d(
#             half_dim, half_dim, kernel_size=3, padding=1, dilation=1, groups=half_dim, bias=False
#         )
#         # Nhánh 2: Tương tác phạm vi rộng hơn nhờ Dilation = 2 (kernel 3x3, padding 2, dilation 2)
#         self.conv_dilated = nn.Conv2d(
#             half_dim, half_dim, kernel_size=3, padding=2, dilation=2, groups=half_dim, bias=False
#         )
        
#         # Conv 1x1 để trộn lại các kênh đặc trưng và khôi phục về d_model
#         self.conv_out = nn.Conv2d(d_model, d_model, kernel_size=1, bias=False)
        
#         self.activation = nn.GELU()
#         self.conv_dropout = nn.Dropout(dropout)
#         self.conv_scale = nn.Parameter(torch.tensor(0.1))

#         # 4. Global Token & Time Conditioning
#         self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
#         self.dropout = nn.Dropout(dropout)


#     def _period_structured_patching(self, x):
#         B, C, T = x.shape
#         P = self.period
#         rem = T % P
#         if rem > 0:
#             prefix = x[:, :, :rem]
#             x = torch.cat([prefix, x], dim=-1)
#         patches = [x[:, :, i::P] for i in range(P)]
#         return torch.stack(patches, dim=2)  # [B, C, P, N_P]

#     def forward(self, x, time_features=None):
#         B, C, T = x.shape
#         P = self.period

#         # 1. Phase-period grid: [B, C, P, N_P]
#         x_grid = self._period_structured_patching(x)
#         N_P = x_grid.shape[-1]

#         # 2. Value embedding trên grid shape: [B, C, P, N_P, 1] -> [B*C, P, N_P, D]
#         x_grid_perm = x_grid.permute(0, 1, 2, 3).unsqueeze(-1)  # [B, C, P, N_P, 1]
#         x_emb = self.value_embedding(x_grid_perm.reshape(B * C, P, N_P, 1))  # [B*C, P, N_P, D]

#         # 3. Tạo và cộng True 2D Positional Embedding
#         dummy_phase = torch.zeros(B * C, P, self.d_model, device=x.device)
#         phase_pos = self.phase_embedding(dummy_phase).unsqueeze(2) # [B*C, P, 1, D]

#         dummy_cycle = torch.zeros(B * C, N_P, self.d_model, device=x.device)
#         cycle_pos = self.cycle_embedding(dummy_cycle).unsqueeze(1) # [B*C, 1, N_P, D]

#         x_emb = x_emb + phase_pos + cycle_pos  # [B*C, P, N_P, D]

#         # 4. Reshape sang 2D Conv format: [B*C, D, P, N_P]
#         x_grid_2d = x_emb.permute(0, 3, 1, 2)

#         # 5. Multi-Scale Depthwise Conv with Dilation, Pre-norm và Scaling
#         norm_x = self.conv_norm(x_grid_2d)
        
#         # Chia đôi số kênh để chạy song song 2 nhánh (Local vs Dilated)
#         x1, x2 = torch.chunk(norm_x, 2, dim=1)
#         feat_local = self.conv_local(x1)
#         feat_dilated = self.conv_dilated(x2)
        
#         conv_combined = torch.cat([feat_local, feat_dilated], dim=1) # Gom lại đủ d_model kênh
        
#         x_conv = self.conv_out(self.activation(conv_combined))
#         x_conv = self.conv_dropout(x_conv)
        
#         x_grid_2d = x_grid_2d + self.conv_scale * x_conv # Residual connection

#         # 6. Cycle Aggregation (Pooling qua chiều N_P)
#         x_phase = x_grid_2d.mean(dim=-1)                 # [B*C, D, P]
#         x_phase = x_phase.permute(0, 2, 1)               # [B*C, P, D]
#         x_phase = x_phase.reshape(B, C, P, self.d_model) # [B, C, P, D]

#         # 7. Global Token & Time Conditioning
#         glb = self.glb_token.expand(B, -1, -1, -1)

#         # 8. Concatenate Global Token & Dropout
#         x_out = torch.cat([x_phase, glb], dim=2)
#         x_out = x_out.reshape(B * C, P + 1, self.d_model)

#         return self.dropout(x_out), C



class PeriodStructured2DEmbedding(nn.Module):
    """
    Period-Structured 2D Embedding for Long-Term Time Series Forecasting.
    
    Kiến trúc Inception-style 2D Patching:
    - Kernel 1x1: Bảo tồn biên độ sắc nét nguyên bản.
    - Kernel 3x3: Bắt xu hướng cục bộ lân cận.
    - Kernel 5x5: Bắt xu hướng dài hơn và độ mượt bao quát.
    """
    def __init__(
        self,
        n_vars,
        d_model,
        period,
        seq_len,
        dropout=0.1,
    ):
        super().__init__()
        self.period = period
        self.d_model = d_model
        
        # Để chia đều d_model cho 3 nhánh một cách an toàn
        # Phần dư (nếu có) sẽ được dồn vào nhánh 1x1
        dim_k3 = d_model // 3
        dim_k5 = d_model // 3
        dim_k1 = d_model - dim_k3 - dim_k5 
        
        # Nhánh 1: Kernel 1x1 (Point-wise sharp locality)
        self.value_embedding_k1 = nn.Conv2d(
            in_channels=1,
            out_channels=dim_k1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        
        # Nhánh 2: Kernel 3x3 (Local smoothing)
        self.value_embedding_k3 = nn.Conv2d(
            in_channels=1,
            out_channels=dim_k3,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        # Nhánh 3: Kernel 5x5 (Wider trend capturing)
        self.value_embedding_k5 = nn.Conv2d(
            in_channels=1,
            out_channels=dim_k5,
            kernel_size=5,
            stride=1,
            padding=2,
            bias=False
        )
        
        # Khởi tạo trọng số Kaiming cho cả 3 nhánh
        nn.init.kaiming_normal_(self.value_embedding_k1.weight, mode='fan_in', nonlinearity='leaky_relu')
        nn.init.kaiming_normal_(self.value_embedding_k3.weight, mode='fan_in', nonlinearity='leaky_relu')
        nn.init.kaiming_normal_(self.value_embedding_k5.weight, mode='fan_in', nonlinearity='leaky_relu')

        # True 2D Positional Embedding
        self.phase_embedding = PositionalEmbedding(d_model)
        self.cycle_embedding = PositionalEmbedding(d_model)

        # Global Token
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        
        self.dropout = nn.Dropout(dropout)

    def _period_structured_patching(self, x):
        B, C, T = x.shape
        P = self.period
        
        rem = T % P
        if rem > 0:
            prefix = x[:, :, :rem]
            x = torch.cat([prefix, x], dim=-1)
            
        patches = [x[:, :, i::P] for i in range(P)]
        return torch.stack(patches, dim=2)  # [B, C, P, N_P]

    def forward(self, x):
        B, C, T = x.shape
        P = self.period

        # 1. Reshape thành lưới không gian 2D -> [B*C, 1, P, N_P]
        x_grid = self._period_structured_patching(x)
        N_P = x_grid.shape[-1]
        x_grid_in = x_grid.reshape(B * C, 1, P, N_P)

        # 2. Multi-scale Patch Embedding (Kernel 1x1 + 3x3 + 5x5)
        # Chạy song song và nối lại (concatenate) theo trục channel (dim=1)
        x_k1 = self.value_embedding_k1(x_grid_in)
        x_k3 = self.value_embedding_k3(x_grid_in)
        x_k5 = self.value_embedding_k5(x_grid_in)
        
        # Gộp lại thành d_model kênh chuẩn: [B*C, d_model, P, N_P]
        x_emb = torch.cat([x_k1, x_k3, x_k5], dim=1)

        # 3. Cộng True 2D Positional Embedding
        # [1, P, d_model] -> [1, d_model, P, 1]
        dummy_phase = torch.zeros(1, P, self.d_model, device=x.device)
        phase_pos = self.phase_embedding(dummy_phase).permute(0, 2, 1).unsqueeze(-1)

        # [1, N_P, d_model] -> [1, d_model, 1, N_P]
        dummy_cycle = torch.zeros(1, N_P, self.d_model, device=x.device)
        cycle_pos = self.cycle_embedding(dummy_cycle).permute(0, 2, 1).unsqueeze(2)

        x_emb = x_emb + phase_pos + cycle_pos  # [B*C, d_model, P, N_P]

        # 4. Cycle Aggregation (Mean Pooling dọc trục chu kỳ)
        # [B*C, d_model, P, N_P] -> mean -> [B*C, d_model, P] -> permute -> [B*C, P, d_model]
        x_phase = x_emb.mean(dim=-1).permute(0, 2, 1)
        x_phase = x_phase.reshape(B, C, P, self.d_model) # [B, C, P, d_model]

        # 5. Mở rộng và nối Global Token
        glb = self.glb_token.expand(B, -1, -1, -1)   # [B, C, 1, d_model]
        x_out = torch.cat([x_phase, glb], dim=2)     # [B, C, P+1, d_model]
        
        # Reshape cho Transformer
        x_out = x_out.reshape(B * C, P + 1, self.d_model)

        return self.dropout(x_out), C

class BlockCrossCycleGlobalEmbedding(nn.Module):
    def __init__(
        self,
        n_vars,
        d_model,
        period=24,             # Độ dài chu kỳ (VD: 24 giờ trong ngày)
        num_cycles=4,          # Số lượng chu kỳ (VD: 4 ngày, tổng L = 96)
        block_size=2,          # Kích thước block gộp (VD: gộp 2 tiếng lại với nhau)
        dropout=0.1,
    ):
        super().__init__()
        self.period = period
        self.num_cycles = num_cycles
        self.block_size = block_size
        
        # Số lượng token khối = Period / block_size (VD: 24 / 2 = 12 blocks)
        self.num_blocks = period // block_size
        
        # Kích thước đầu vào cho Linear = block_size * num_cycles (VD: 2 * 4 = 8 chiều)
        token_input_dim = block_size * num_cycles
        
        # Linear projection cho từng token gộp đa chu kỳ
        self.value_embedding = nn.Linear(token_input_dim, d_model, bias=False)
        # Cycle Positional Embedding
        self.cycle_embedding = nn.Parameter(
            torch.randn(1, 1, 1, 1, num_cycles)
        )
        
        # Global Token đại diện cho toàn bộ chuỗi/đặc trưng (Channel-Dependent / Global context)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x, time_features=None):
        """
        Args:
            x: Tensor chuỗi thời gian thô, shape [B, C, L=96]
            time_features: Tensor thông tin thời gian phụ trợ (nếu có), shape [B, L, time_feature_dim]
        Returns:
            x: Tensor embedding sẵn sàng cho Transformer, shape [B * C, num_blocks + 1 (13), d_model]
            C: Số lượng biến (n_vars)
        """
        B, C, L = x.shape
        
        # 1. Định hình chuỗi 96 thành lưới 2D: [Cycles x Period] -> [B, C, 4, 24]
        x = x.reshape(B, C, self.num_cycles, self.period)
        
        # 2. Chia Period thành các block nhỏ: [B, C, num_cycles (4), num_blocks (12), block_size (2)]
        x = x.view(B, C, self.num_cycles, self.num_blocks, self.block_size)
        
        # 3. Hoán vị và flatten để gộp (block_size * num_cycles) thành 1 vector cho mỗi block
        x = x.permute(0, 1, 3, 4, 2) # [B, C, num_blocks, block_size, num_cycles]
        x = x + self.cycle_embedding
        x = x.reshape(B, C, self.num_blocks, self.block_size * self.num_cycles) # [B, C, 12, 8]
        
        # 4. Gộp Batch và Channels để đưa qua lớp Linear Embedding tuyến tính
        x = x.reshape(B * C, self.num_blocks, self.block_size * self.num_cycles) # [B * C, 12, 8]
        
        # Chiếu sang không gian d_model và cộng Positional Embedding
        x = self.value_embedding(x) + self.position_embedding(x) # [B * C, 12, d_model]
        
        # Trả lại cấu trúc tách biệt Batch và Channels: [B, C, 12, d_model]
        x = x.reshape(B, C, self.num_blocks, -1)

        # 5. Chuẩn bị Global Token
        glb = self.glb_token.expand(B, -1, -1, -1) # [B, C, 1, d_model]
        
        # 6. Concat Global Token vào cuối chuỗi các block tokens
        # x: [B, C, 12, d_model] + glb: [B, C, 1, d_model] -> [B, C, 13, d_model]
        x = torch.cat([x, glb], dim=2)
        
        # 7. Flatten về định dạng chuẩn cho Transformer Encoder: [B * C, num_blocks + 1, d_model]
        token_num = x.shape[2]
        x = x.reshape(B * C, token_num, -1)
        
        return self.dropout(x), C

class PeriodStructuredPatchEmbedding(nn.Module):
    def __init__(
        self,
        n_vars,
        d_model,
        period,
        seq_len,
        dropout,
        use_time_features=True,
        time_feature_dim=2,
    ):
        super().__init__()
        self.period = period
        self.seq_len = seq_len
        self.use_time = use_time_features
        self.d_model = d_model

        self.n_p = math.ceil(seq_len / period)
        self.value_embedding = nn.Linear(self.n_p, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.dropout = nn.Dropout(dropout)

        if self.use_time:
            self.time_context = nn.Sequential(
                nn.Linear(time_feature_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.time_scale = nn.Parameter(torch.tensor(0.1))

    def _period_structured_patching(self, x):
        B, C, T = x.shape
        P = self.period
        rem = T % P
        x_pad = torch.cat([x[:, :, :rem], x], dim=-1) if rem > 0 else x
        N_P = x_pad.shape[-1] // P
        patches = [x_pad[:, :, i::P] for i in range(P)]
        return torch.stack(patches, dim=2).reshape(B * C, P, N_P)

    def forward(self, x, time_features=None):
        B, C, _ = x.shape
        P = self.period

        x_in = self._period_structured_patching(x)
        x = self.value_embedding(x_in) + self.position_embedding(x_in)
        x = x.reshape(B, C, P, -1)

        glb = self.glb_token.expand(B, -1, -1, -1)
        if self.use_time and time_features is not None:
            time_ctx = self.time_context(time_features).mean(dim=1)[:, None, None, :]
            glb = glb + self.time_scale * time_ctx + time_ctx

        x = torch.cat([x, glb], dim=2).reshape(B * C, P + 1, -1)
        return self.dropout(x), C

class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        self.k = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad_l = (self.k - 1) // 2
        pad_r = self.k - 1 - pad_l
        x_pad = torch.cat(
            [x[:, :1].expand(-1, pad_l, -1), x, x[:, -1:].expand(-1, pad_r, -1)],
            dim=1,
        )
        trend = self.avg(x_pad.transpose(1, 2)).transpose(1, 2)
        return x - trend, trend
    
# =====================================================================
# 2. TREND MLP & HELPERS
# =====================================================================
class Transpose(nn.Module):
    def __init__(self, *dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.transpose(*self.dims)

class FlattenHead(nn.Module):
    def __init__(self, nf, target_window, head_dropout=0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(nf, target_window),
            nn.Dropout(head_dropout),
        )

    def forward(self, x):
        return self.net(x)

class TrendMLP(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        enc_in,
        hidden_dim=256,
        channel_mixing=True,
        use_time_features=True,
        use_future_cal=True,
        calendar_feature_dim=2,
        time_dropout=0.0005,
        channel_dropout=0.0005,
    ):
        super().__init__()
        self.channel_mixing = channel_mixing
        self.use_time = use_time_features
        self.use_future_cal = use_future_cal

        self.linear_trend = nn.Linear(seq_len, pred_len)
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.ReLU(),
            nn.Dropout(time_dropout),
            nn.Linear(hidden_dim, pred_len),
        )

        if self.use_time:
            self.cal_scale = nn.Parameter(torch.zeros(1))
            if self.use_future_cal:
                self.cal_channel = nn.Linear(calendar_feature_dim, enc_in)
            else:
                self.cal_time = nn.Linear(seq_len, pred_len)

        if self.channel_mixing:
            self.channel_norm = nn.LayerNorm(enc_in)
            self.channel_mlp = nn.Sequential(
                nn.Linear(enc_in, enc_in * 2),
                nn.ReLU(),
                nn.Dropout(channel_dropout),
                nn.Linear(enc_in * 2, enc_in),
            )

    def forward(self, x, cal_feat=None, future_cal_feat=None):
        x_trans = x.transpose(1, 2)
        out = (self.time_mlp(x_trans) + self.linear_trend(x_trans)).transpose(1, 2)

        if self.use_time:
            cal = None
            if self.use_future_cal and future_cal_feat is not None:
                cal = self.cal_channel(future_cal_feat)
            elif cal_feat is not None:
                cal = self.cal_channel(self.cal_time(cal_feat.transpose(1, 2)).transpose(1, 2))

            if cal is not None:
                out = out + self.cal_scale * cal

        if self.channel_mixing:
            out = out + self.channel_mlp(self.channel_norm(out))
        return out

    
# =====================================================================
# 3. FULL MODEL
# =====================================================================
class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        # print(configs)
        self.patch_len = int(configs.patch_len)
        self.stride = int(configs.stride)
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Tuỳ chọn RevIN: 'preRevIN' hoặc 'onlyRevINTrend'
        self.revin_mode = getattr(configs, "revin_mode", "onlyRevINTrend")
        self.use_global_token = getattr(configs, "use_global_token", True)
        # Tuỳ chọn Embedding: 'global' hoặc 'period', 'period_2d', 'block_period', 'downsampling'
        self.patch_type = getattr(configs, "patch_type", "global").lower()

        master_time = getattr(configs, "use_time_features", True)
        self.use_seasonal_time = master_time and getattr(configs, "use_seasonal_time", False)
        self.use_trend_time = master_time and getattr(configs, "use_trend_time", True)
        self.use_future_cal = getattr(configs, "use_future_cal", True)

        self.seasonal_time_idx = getattr(configs, "seasonal_time_idx", [0,1,2,3])
        self.trend_time_idx = getattr(configs, "trend_time_idx", [2])
        self.trend_channel_mixing = getattr(configs, "trend_channel_mixing", False)
        self.trend_model_type = getattr(configs, "trend_model", "mlp").lower()
        self.use_cross_attn = getattr(configs, "use_cross_attn", True)
        self.norm_type = getattr(configs, "norm_type", "std")

        seasonal_dim = len(self.seasonal_time_idx)
        trend_dim = len(self.trend_time_idx)

        # In cấu hình model
        print("\n" + "=" * 55)
        print(">> MODEL CONFIGURATIONS (DePatchTST + TrendMLP):")
        print(f" - Task Name          : {self.task_name}")
        print(f" - Patch Type         : {self.patch_type}")
        print(f" - Patch Length       : {self.patch_len} (Stride: {self.stride})")
        print(f" - Sequence / Pred Len: {self.seq_len} -> {self.pred_len}")
        print(f" - Trend Model Type   : {self.trend_model_type.upper()}")
        print(f" - RevIN Mode         : {self.revin_mode}")
        print(f" - Use Global Token   : {self.use_global_token}")
        print(f" - Use Cross-Attention: {self.use_cross_attn}")
        print(f" - Master Time Switch : {master_time}")
        print(f" - Use Seasonal Time  : {self.use_seasonal_time} (Indices: {self.seasonal_time_idx})")
        print(f" - Use Trend Time     : {self.use_trend_time} (Indices: {self.trend_time_idx})")
        print(f" - Trend channel mix  : {self.trend_channel_mixing}")
        print(f" - Use Future Calendar: {self.use_future_cal}")
        print("=" * 55 + "\n")

        self.decomp = SeriesDecomp(getattr(configs, "moving_avg", 25))
        self.trend_module = TrendMLP(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=configs.enc_in,
            hidden_dim=getattr(configs, "trend_hidden", configs.d_model),
            channel_mixing=getattr(configs, "trend_channel_mixing", self.trend_channel_mixing),
            use_time_features=self.use_trend_time,
            use_future_cal=self.use_future_cal,
            calendar_feature_dim=trend_dim,
            time_dropout=configs.dropout,
            channel_dropout=configs.dropout,
        )

        if self.patch_type == "period":
            self.patch_embedding = PeriodStructuredPatchEmbedding(
                n_vars=configs.enc_in,
                d_model=configs.d_model,
                period=self.patch_len,
                seq_len=self.seq_len,
                dropout=configs.dropout,
                use_time_features=self.use_seasonal_time,
                time_feature_dim=seasonal_dim,
            )
            total_tokens = self.patch_len + 1
        elif self.patch_type == "period_2d":
            self.patch_embedding = PeriodStructured2DEmbedding(
                n_vars=configs.enc_in,
                d_model=configs.d_model,
                period=self.patch_len,
                seq_len=self.seq_len,
                dropout=configs.dropout
            )
            total_tokens = self.patch_len + 1
            # total_tokens = self.patch_len  // 2 + 1

        elif self.patch_type == "global":
            self.patch_embedding = PatchGlobalEmbedding(
                configs.enc_in,
                configs.d_model,
                self.patch_len,
                self.stride,
                configs.dropout,
                use_time_features=self.use_seasonal_time,
                time_feature_dim=seasonal_dim,
            )
            total_tokens = ((self.seq_len - self.patch_len) // self.stride) + 2
        elif self.patch_type == "block_period":
            block_size = 6
            patch_len = 24
            self.patch_embedding = BlockCrossCycleGlobalEmbedding(
                n_vars=configs.enc_in,
                d_model=configs.d_model,
                period=patch_len,
                num_cycles=(self.seq_len // patch_len),
                block_size=block_size,
                dropout=configs.dropout,
            )
            total_tokens = (patch_len // block_size) + 1
        elif self.patch_type == "downsampling":
            self.patch_embedding = PatchDownsamplingEmbedding(
                n_vars=configs.enc_in,
                d_model=configs.d_model,
                patch_len=self.patch_len,
                stride=self.stride,
                dropout=configs.dropout,
                m_patches=self.seq_len // self.patch_len - 1,
                use_time_features=self.use_seasonal_time,
                time_feature_dim=seasonal_dim
            )
            total_tokens = self.seq_len // self.patch_len  - 1 + 1
        else:
            self.patch_embedding = PatchEmbedding(
                configs.d_model, self.patch_len, self.stride, self.stride, configs.dropout
            )
            total_tokens = int((self.seq_len - self.patch_len) / self.stride + 2)

        self.head_nf = configs.d_model * total_tokens

        self.encoder = Encoder(
            [
                EncoderLayer_Custom(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout),
                        configs.d_model,
                        configs.n_heads,
                    ) if self.use_cross_attn else None,
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    use_cross_attn=self.use_cross_attn,
                    n_vars=configs.enc_in,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(
                Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2)
            ),
        )
  
        self.head = FlattenHead(self.head_nf, configs.pred_len, configs.dropout)

    def _norm(self, x):
        mean = x.mean(dim=1, keepdim=True).detach()
        std = torch.sqrt(torch.var(x - mean, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        return (x - mean) / std, mean, std

    def _seasonal_backbone(self, seasonal, x_mark_enc=None, x_mark_dec=None):
        seasonal = seasonal.transpose(1, 2)

        if self.patch_type in ["period", "global"]:
            enc_out, n_vars = self.patch_embedding(seasonal, time_features=None)
        else:
            enc_out, n_vars = self.patch_embedding(seasonal)

        enc_out, _ = self.encoder(enc_out)
        enc_out = enc_out.reshape(-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]).permute(0, 1, 3, 2)
        if self.seasonal_time_idx is not None and self.use_seasonal_time:
            return self.head(enc_out, x_mark_dec=x_mark_dec, trend_time_idx=self.seasonal_time_idx).transpose(1, 2)
        return self.head(enc_out).transpose(1, 2)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        cal_feat, future_cal_feat = None, None
        if self.use_trend_time:
            if x_mark_enc is not None:
                cal_feat = x_mark_enc[:, :, self.trend_time_idx]
            if self.use_future_cal and x_mark_dec is not None:
                future_cal_feat = x_mark_dec[:, -self.pred_len :, self.trend_time_idx]

        if self.revin_mode == "preRevIN":
            x_norm, mean, std = self._norm(x_enc)
            seasonal_part, trend_part = self.decomp(x_norm)
            seasonal_out = self._seasonal_backbone(seasonal_part, x_mark_enc)
            trend_out = self.trend_module(trend_part, cal_feat=cal_feat, future_cal_feat=future_cal_feat)
            return (seasonal_out + trend_out) * std + mean

        if self.revin_mode == "onlyRevINTrend":
            seasonal_part, trend_part = self.decomp(x_enc)
            trend_norm, mean, std = self._norm(trend_part)
            trend_out = (
                self.trend_module(trend_norm, cal_feat=cal_feat, future_cal_feat=future_cal_feat) * std + mean
            )
            seasonal_out = self._seasonal_backbone(seasonal_part, x_mark_enc, x_mark_dec )
            # print(f"seasonal_out shape: {seasonal_out.shape}, trend_out shape: {trend_out.shape}")
            return seasonal_out + trend_out

        raise ValueError(f"Unsupported revin_mode: {self.revin_mode}")

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ["long_term_forecast", "short_term_forecast"]:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len :, :]
        return None




# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from layers.Embed import PositionalEmbedding
# from layers.SelfAttention_Family import AttentionLayer, FullAttention
# from layers.Transformer_EncDec import Encoder


# class EncoderLayer_Custom(nn.Module):
#     def __init__(
#         self,
#         self_attention,
#         cross_attention,
#         d_model,
#         d_ff=None,
#         dropout=0.1,
#         activation="relu",
#         use_cross_attn=True,
#         n_vars=None,
#     ):
#         super().__init__()
#         d_ff = d_ff or 4 * d_model
#         self.self_attention = self_attention
#         self.cross_attention = cross_attention
#         self.use_cross_attn = use_cross_attn
#         self.n_vars = n_vars

#         self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
#         self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm3 = nn.LayerNorm(d_model)
#         if use_cross_attn:
#             self.norm2 = nn.LayerNorm(d_model)
#         self.dropout = nn.Dropout(dropout)
#         self.activation = F.relu if activation == "relu" else F.gelu

#     def forward(self, x, attn_mask=None, tau=None, delta=None):
#         # 1. Intra-variable self-attention
#         new_x, _ = self.self_attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=None)
#         x = self.norm1(x + self.dropout(new_x))

#         # 2. Inter-variable attention (Global Tokens)
#         if self.use_cross_attn and self.cross_attention is not None and self.n_vars is not None:
#             B = x.shape[0] // self.n_vars
#             C, D = self.n_vars, x.shape[-1]

#             x_glb_ori = x[:, -1, :].unsqueeze(1)
#             x_glb = torch.reshape(x_glb_ori, (B, C, D))

#             x_glb_attn, _ = self.cross_attention(x_glb, x_glb, x_glb, attn_mask=None, tau=tau, delta=delta)
#             x_glb_attn = torch.reshape(self.dropout(x_glb_attn), (B * C, D)).unsqueeze(1)

#             x_glb = self.norm2(x_glb_ori + x_glb_attn)
#             x = torch.cat([x[:, :-1, :], x_glb], dim=1)

#         # 3. FFN
#         y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
#         y = self.dropout(self.conv2(y).transpose(-1, 1))

#         return self.norm3(x + y), None


# class PatchGlobalEmbedding(nn.Module):
#     def __init__(
#         self,
#         n_vars,
#         d_model,
#         patch_len,
#         stride,
#         dropout,
#         use_time_features=True,
#         time_feature_dim=2,
#     ):
#         super().__init__()
#         self.patch_len = patch_len
#         self.stride = stride
#         self.use_time = use_time_features
#         self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
#         self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
#         self.position_embedding = PositionalEmbedding(d_model)
#         self.dropout = nn.Dropout(dropout)

#         if self.use_time:
#             self.time_context = nn.Sequential(
#                 nn.Linear(time_feature_dim, d_model),
#                 nn.GELU(),
#                 nn.Linear(d_model, d_model),
#             )
#             self.time_scale = nn.Parameter(torch.tensor(0.1))

#     def forward(self, x, time_features=None):
#         B, C, _ = x.shape
#         x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
#         patch_num = x.shape[-2]
#         x = x.reshape(B * C, patch_num, self.patch_len)

#         x = self.value_embedding(x) + self.position_embedding(x)
#         x = x.reshape(B, C, patch_num, -1)

#         glb = self.glb_token.expand(B, -1, -1, -1)
#         if self.use_time and time_features is not None:
#             time_ctx = self.time_context(time_features).mean(dim=1)[:, None, None, :]
#             glb = glb + self.time_scale * time_ctx + time_ctx

#         x = torch.cat([x, glb], dim=2).reshape(B * C, patch_num + 1, -1)
#         return self.dropout(x), C


# class Transpose(nn.Module):
#     def __init__(self, *dims):
#         super().__init__()
#         self.dims = dims

#     def forward(self, x):
#         return x.transpose(*self.dims)


# class FlattenHead(nn.Module):
#     def __init__(self, nf, target_window, head_dropout=0):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Flatten(start_dim=-2),
#             nn.Linear(nf, target_window),
#             nn.Dropout(head_dropout),
#         )

#     def forward(self, x):
#         return self.net(x)


# class Model(nn.Module):
#     def __init__(self, configs):
#         super().__init__()
#         self.patch_len = int(configs.patch_len)
#         self.stride = int(configs.stride)
#         self.task_name = configs.task_name
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len
#         self.use_revin = getattr(configs, "use_revin", True)
#         self.use_cross_attn = getattr(configs, "use_cross_attn", True)

#         master_time = getattr(configs, "use_time_features", True)
#         self.use_seasonal_time = master_time and getattr(configs, "use_seasonal_time", False)
#         self.seasonal_time_idx = getattr(configs, "seasonal_time_idx", [0, 1, 2, 3])
#         seasonal_dim = len(self.seasonal_time_idx)

#         print("\n" + "=" * 55)
#         print(">> MODEL CONFIGURATIONS (PatchTST + Global Token):")
#         print(f" - Task Name          : {self.task_name}")
#         print(f" - Patch Length       : {self.patch_len} (Stride: {self.stride})")
#         print(f" - Sequence / Pred Len: {self.seq_len} -> {self.pred_len}")
#         print(f" - Use RevIN          : {self.use_revin}")
#         print(f" - Use Cross-Attention: {self.use_cross_attn}")
#         print(f" - Use Time Features  : {self.use_seasonal_time} (Indices: {self.seasonal_time_idx})")
#         print("=" * 55 + "\n")

#         self.patch_embedding = PatchGlobalEmbedding(
#             n_vars=configs.enc_in,
#             d_model=configs.d_model,
#             patch_len=self.patch_len,
#             stride=self.stride,
#             dropout=configs.dropout,
#             use_time_features=self.use_seasonal_time,
#             time_feature_dim=seasonal_dim,
#         )
#         total_tokens = ((self.seq_len - self.patch_len) // self.stride) + 2
#         self.head_nf = configs.d_model * total_tokens

#         self.encoder = Encoder(
#             [
#                 EncoderLayer_Custom(
#                     AttentionLayer(
#                         FullAttention(False, configs.factor, attention_dropout=configs.dropout),
#                         configs.d_model,
#                         configs.n_heads,
#                     ),
#                     AttentionLayer(
#                         FullAttention(False, configs.factor, attention_dropout=configs.dropout),
#                         configs.d_model,
#                         configs.n_heads,
#                     ) if self.use_cross_attn else None,
#                     configs.d_model,
#                     configs.d_ff,
#                     dropout=configs.dropout,
#                     activation=configs.activation,
#                     use_cross_attn=self.use_cross_attn,
#                     n_vars=configs.enc_in,
#                 )
#                 for _ in range(configs.e_layers)
#             ],
#             norm_layer=nn.Sequential(
#                 Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2)
#             ),
#         )

#         self.head = FlattenHead(self.head_nf, configs.pred_len, configs.dropout)

#     def _norm(self, x):
#         mean = x.mean(dim=1, keepdim=True).detach()
#         std = torch.sqrt(torch.var(x - mean, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
#         return (x - mean) / std, mean, std

#     def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
#         if self.use_revin:
#             x_in, mean, std = self._norm(x_enc)
#         else:
#             x_in = x_enc

#         x_in = x_in.transpose(1, 2)  # [B, C, L]

#         time_feat = None
#         if self.use_seasonal_time and x_mark_enc is not None:
#             time_feat = x_mark_enc[:, :, self.seasonal_time_idx]

#         enc_out, n_vars = self.patch_embedding(x_in, time_features=time_feat)
#         enc_out, _ = self.encoder(enc_out)
#         enc_out = enc_out.reshape(-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]).permute(0, 1, 3, 2)
#         dec_out = self.head(enc_out).transpose(1, 2)

#         if self.use_revin:
#             dec_out = dec_out * std + mean

#         return dec_out

#     def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
#         if self.task_name in ["long_term_forecast", "short_term_forecast"]:
#             return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
#         return None