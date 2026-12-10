`ggml-common.h` is copied from llama.cpp (ggml-org/llama.cpp, commit d264076, `ggml/src/ggml-common.h`), MIT licence
(see `LICENSE`). The only change is the licence notice added at the top of the file. Project Neo uses it for the
quantized block layouts and the IQ grid tables, so that its own dequantization reads the same bytes as llama.cpp.
