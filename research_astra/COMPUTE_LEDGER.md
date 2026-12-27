# Compute ledger

**Used 60.3 of 360 GPU-minutes**, counted as the whole time a job held the GPU, failures included. One job at a time. Peak 22.8 GB reserved by PyTorch plus about 0.6 GB of CUDA context, under the 24 GB target. About 1.15 M row-forwards (one prompt or one generated token each).

**Machine reset.** The next login session after the 02:14 job on 2026-12-24 began around 02:16:35, and a file written at that moment was empty afterwards, so the machine most likely reset abruptly during an X6 capture. System logs from then are gone and later ones show no GPU error, so the cause is unknown; load from this job cannot be ruled out. The lost job is charged 150 s, an upper estimate. Every later job ran in gentle mode: smaller batches, idle time after each forward pass, 8 CPU threads, a pause above 70 C, 45 s rests. Highest temperature seen afterwards: 67 C. No power, clock or driver setting was changed.

| Job | Est. min | Actual min | Peak GB | Row-forwards | What it told us |
|---|---|---|---|---|---|
| x0_validate:base,e05 | 4.0 | 0.1 | 22.68 | 0 | failed: out of memory under the cap |
| x0_validate:base,e05 | 4.0 | 0.9 | 20.56 | 5,754 | loader exact: 63/64 saved outputs reproduced |
| x1:capture | 1.0 | 0.2 | 22.75 | 358 | failed: out of memory under the cap |
| x1:capture | 1.0 | 0.2 | 19.96 | 412 | expert means per layer and region |
| x1:run:pilot:8 | 2.0 | 1.2 | 22.12 | 33,282 | bias hypothesis wrong; constant and remainder redundant |
| x1:run:regions_pilot:8 | 2.0 | 1.3 | 22.12 | 36,506 | security sits on user content, drift on the suffix |
| x1:capture | 1.0 | 0.2 | 22.5 | 662 | expert means per layer and region |
| x1:run:val_A:41 | 2.0 | 4.1 | 22.76 | 121,537 | full val: gate confirmed, a constant suffices there |
| x1:run:val_B:20 | 2.0 | 2.3 | 22.12 | 67,692 | one direction, dose matters |
| x1:run:val_C:20 | 2.0 | 2.3 | 22.12 | 66,943 | dose-response of the clean-data vector |
| x3:e05:val_e05 | 2.0 | 1.3 | 22.01 | 38,570 | trusted instructions also suppressed |
| x3:lora:val_lora | 2.0 | 1.2 | 20.38 | 9,649 | same under a generic system prompt |
| x3:routed:val_routed | 2.0 | 0.6 | 20.22 | 9,146 | same under a generic system prompt |
| x4:val_factorial | 2.5 | 1.4 | 22.06 | 34,437 | keys enough, values mostly enough |
| x4:val_windows | 2.5 | 2.4 | 22.12 | 68,225 | keys late, values earlier |
| x4b_attention | 1.0 | 0.3 | 19.64 | 1,230 | attention moves off the injected text |
| x5:e05:dev:20 | 1.2 | 1.0 | 22.1 | 33,221 | misleading pilot (20 items) |
| x5:e05:held:120 | 7.2 | 6.3 | 22.15 | 217,725 | held-out: overturned C4 and C5 |
| x5:lora:held:120 | 2.4 | 3.3 | 22.23 | 55,202 | mild over-suppression |
| x5:routed:held:120 | 2.4 | 1.5 | 22.11 | 45,826 | mild over-suppression |
| x1:run:test_A:42 | 5.0 | 4.3 | 22.09 | 121,876 | held-out: C1, C2 confirmed |
| x6:capture (interrupted by the machine reset) | 4.0 | 2.5 | - | 0 | nothing: the machine reset |
| x6:capture:e05 | 3.0 | 0.6 | 18.3 | 1,242 | base + E05 residual means |
| x6:capture:lora | 3.0 | 0.4 | 18.7 | 621 | H12: shared direction |
| x6:capture:routed | 3.0 | 0.3 | 18.28 | 621 | H12: shared direction |
| x7:null | 1.5 | 0.3 | 17.73 | 500 | random edits do not share it |
| x7:transplant:12:val | 6.0 | 2.7 | 19.73 | 27,195 | transplants defend the base |
| x7:transplant:14:test | 6.0 | 2.0 | 19.64 | 19,183 | held-out: T1 confirmed |
| x7:sep:60 | 6.0 | 3.3 | 19.36 | 33,860 | T2: holds for routed, not LoRA |
| x8:payload+sep | 9.0 | 6.9 | 20.08 | 61,763 | clean-data direction works on any word and on SEP |
| x8:replay | 1.5 | 0.4 | 17.71 | 1,190 | v hook reproduces E09 exactly (32/32) |
| x8:strong | 7.0 | 4.4 | 19.74 | 39,270 | v does not transfer to SEP |
