# little-infer

Ternary (`t2`) and `q8` GEMM/GEMV CPU (`gemm/`) and Vulkan (`vulkan/`) inference kernels and training utilities.

## Related repositories in [little-stack](https://github.com/stellarie/little-stack)

- [little-ocr](https://github.com/stellarie/little-ocr) — Ultra-lightweight ternary Pan-CJK and historical character recogniser built on `little_t2_gemm` and `little_q8_gemv`.
- [mimi-chess](https://github.com/stellarie/mimi-chess) — Looped Transformer chess bot (`mimi-chess/` submodule) trained with `little-infer`'s Vulkan backend, featuring neural Alpha-Beta + bitboard SWAR NNUE search and a FastAPI web UI.
