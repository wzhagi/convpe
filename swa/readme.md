## Sliding Window Attention with lookahead global key-values
I train two tiny models using size 128 Sliding Window Shared-KV Gated Multi-Query Attention with lookahead global key-values. (Deepseek v4.1 + Minimax M4)

Layer 0-9 generate global key-values from the hidden states after its attention layer. Layer 0,1 use pure sliding window attention. Layer 2-11 lookahead **layer_index - 2** global key-values and concatenate them with the sliding window key-values.

![](wikitext103.png)