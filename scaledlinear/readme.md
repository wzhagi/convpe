## ConvPE intergration with Scaled Linear Layers

Scaled Linear Layers: https://arxiv.org/abs/2605.26895

I tried two ways to integrate ConvPE with Scaled Linear Layers.

1. **Full** that add pre and post RMSNorm to both projection and convolution layers.

2. **Partial** that only add pre-RMSNorm to the projection layer and post-RMSNorm to the convolution layer.

I trained four tiny Gated Multi-Query Attention K=V models on WikiText-103 with Muon and AdamW.
RoPE(14.7M) use dim_rope=64. ConvPE(15.5M +5.4%) use w128d4.
All normalization layers use weight decay to 1 which means using **weight + 1** as the **scale_factor**.

![](wikitext103.png)

Experiments shows that ConvPE with Full Scaled Linear Layers is the optimal choice.