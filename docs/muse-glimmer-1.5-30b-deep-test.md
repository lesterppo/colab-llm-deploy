# Muse Glimmer 1.5 30B IQ3_M — deep test (2026-12-20, free T4)

Route: community imatrix IQ3_M GGUF 11.93 GiB, llama.cpp main
7e9975545 lean CUDA arch75 (FORCE_CUBLAS, FA off), text-only
ctx 8192, port 18080. Load 105.1 s, peak VRAM 12,851 MiB, decode
6.42 tok/s. Apache-2.0.

66 graded items both phases: tools 12/12 parsed + correct args;
dependent/parallel/error-recovery/invalid-arg chains OK; 10-step
simulated agent task 10/10, 0 repeats; coding 8/8 + hard 6/6
executed asserts; math 8/8; needle 4k pass, 8k empty at
max_tokens=64 (reasoning budget, pitfall 31); Chinese/Cantonese
4/6; reasoning low vs high both correct (106 vs 290 tokens).
32k server loads, 11k-prompt needle PASS but 967 s wall.
Vendor BF16/xhigh scores are not IQ3 numbers. Gaps: vision,
1M ctx, stock mmvq speed, DFlash drafter.
Recipe: llm/muse-glimmer-1.5-30b-iq3/.
