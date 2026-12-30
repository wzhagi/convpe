## Normalized Linear Layers and Learnable Padding

**Normalized Linear Layer**: https://arxiv.org/abs/2605.26895

I train four tiny Gated Multi-Query Attention K=V models on WikiText-103 with Normalized Linear Layers. All normalization layers use weight decay to 1 which means using **weight + 1** as the **scale_factor**. RoPE(14.7M) use dim_rope=64. ConvPE(15.5M +5.4%) use w128d4. ConvPE Normed use Normalized Linear Layers. ConvPE Normed LearnPad use Normalized Linear Layers and Learnable Padding.


![](wikitext103.png)

Experiments shows that both Normalized Linear Layers and Learnable Padding improve the performance of ConvPE.