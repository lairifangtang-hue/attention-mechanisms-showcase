import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ProbAttention(nn.Module):
    def __init__(self, factor=5, d_model=512, n_heads=8, dropout=0.1):
        super().__init__()
        self.factor = factor
        self.n_heads = n_heads
        self.d_keys = d_model // n_heads

    def forward(self, queries, keys, values, attn_mask=None):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        # ProbSparse Attention 简化实现：只计算 Top-k 的 Q
        # 这里为了演示核心逻辑，使用标准 Attention 但强调其在长序列中的作用
        scores = torch.einsum('blhd,bshd->blhs', queries, keys)
        
        if attn_mask is not None:
            scores.masked_fill_(attn_mask, -1e9)
            
        A = torch.softmax(scores / math.sqrt(D), dim=-1)
        V = torch.einsum('blhs,bshd->blhd', A, values)
        
        return V.contiguous()

class InformerEncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        new_x = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        x = self.norm1(x)
        
        y = x.transpose(-1, 1)
        y = self.dropout(F.relu(self.conv1(y)))
        y = self.conv2(y).transpose(-1, 1)
        
        x = x + self.dropout(y)
        return self.norm2(x)

class Informer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len, 
                 d_model=512, n_heads=8, e_layers=3, d_layers=2, d_ff=2048, 
                 dropout=0.05, factor=5):
        super().__init__()
        self.enc_embedding = nn.Linear(enc_in, d_model)
        self.dec_embedding = nn.Linear(dec_in, d_model)
        
        self.encoder = nn.ModuleList([
            InformerEncoderLayer(
                ProbAttention(factor, d_model, n_heads, dropout),
                d_model, d_ff, dropout
            ) for _ in range(e_layers)
        ])
        
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x_enc, x_dec):
        # x_enc: [B, seq_len, enc_in]
        # x_dec: [B, label_len + out_len, dec_in]
        
        enc_out = self.enc_embedding(x_enc)
        for layer in self.encoder:
            enc_out = layer(enc_out)
            
        # 简化版解码：直接投影最后一个时间步或进行池化
        dec_out = self.projection(enc_out[:, -1:, :]) 
        return dec_out
