# v2 and v3 CNN architectures

Code for the two CNN families designed in my bachelor thesis: v2 and v3, each in three sizes (Small, Medium,
Large) for CPU latency budgets of 3, 10 and 21 ms (ONNX Runtime, 1 thread, batch 1, 364x272 input).

The repository holds the architecture only. Training was done on company data with the company's training
pipeline, which is confidential and not included. Proxy training, ablation runs, profiling and plotting scripts
are also left out, since they were one-off experiments. All results are reported in the thesis.

## Credits

All praise to timm and Ross Wightman for providing most of the code source code. 
