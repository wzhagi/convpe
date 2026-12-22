## Sliding Window Attention with lookahead reused global key-values
I train two tiny models using size 128 Sliding Window Shared-KV Gated Multi-Query Attention with lookahead reused global key-values. (Deepseek v4.1 CSA2(1) + Minimax M4)

Layer 0,4 generate global key-values. Layer 0,1 use pure sliding window attention. Layer 2,3,4,5 look-ahead layer 0 global key-values. Layer 6,7,8,9,10,11 lookahead layer 4 global key-values.

![](wikitext103.png)