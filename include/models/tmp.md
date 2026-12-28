name: token_embd.weight
dtype: f16
shape: (896, 151936, 1, 1)
stride: (2, 1792, 272269312, 272269312)
offset: 0

name: blk.0.attn_norm.weight
dtype: f32
shape: (896, 1, 1, 1)
stride: (4, 3584, 3584, 3584)
offset: 272269312

name: blk.0.ffn_down.weight
dtype: f16
shape: (4864, 896, 1, 1)
stride: (2, 9728, 8716288, 8716288)
offset: 272272896

name: blk.0.ffn_gate.weight
dtype: f16
shape: (896, 4864, 1, 1)
stride: (2, 1792, 8716288, 8716288)
offset: 280989184

name: blk.0.ffn_up.weight
dtype: f16
shape: (896, 4864, 1, 1)
stride: (2, 1792, 8716288, 8716288)
offset: 289705472

name: blk.0.ffn_norm.weight
dtype: f32
shape: (896, 1, 1, 1)
stride: (4, 3584, 3584, 3584)
offset: 298421760

name: blk.0.attn_k.bias
dtype: f32
shape: (128, 1, 1, 1)
stride: (4, 512, 512, 512)
offset: 298425344

name: blk.0.attn_k.weight
dtype: f16
shape: (896, 128, 1, 1)
stride: (2, 1792, 229376, 229376)
offset: 298425856

name: blk.0.attn_output.weight
dtype: f16
shape: (896, 896, 1, 1)
stride: (2, 1792, 1605632, 1605632)
offset: 298655232

name: blk.0.attn_q.bias
dtype: f32
shape: (896, 1, 1, 1)
stride: (4, 3584, 3584, 3584)
offset: 300260864

name: blk.0.attn_q.weight
dtype: f16
shape: (896, 896, 1, 1)
stride: (2, 1792, 1605632, 1605632)
offset: 300264448

name: blk.0.attn_v.bias
dtype: f32
shape: (128, 1, 1, 1)
stride: (4, 512, 512, 512)
offset: 301870080

name: blk.0.attn_v.weight
dtype: f16
shape: (896, 128, 1, 1)
stride: (2, 1792, 229376, 229376)
offset: 301870592

.
.
.

name: output_norm.weight
dtype: f32
shape: (896, 1, 1, 1)
stride: (4, 3584, 3584, 3584)
offset: 988205056