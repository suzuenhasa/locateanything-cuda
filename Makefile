NVCC      := /usr/local/cuda/bin/nvcc
ARCH      := -arch=sm_75
NVCCFLAGS := -O3 $(ARCH) -std=c++17 -Xcompiler "-Wall -Wextra -Wno-unused-parameter" -Isrc
LDFLAGS   := -lcublas -ljpeg -lpng16 -lz

all: locateanything_gpu

locateanything_gpu: src/locateanything_gpu.cu src/image_io.h src/bpe_tokenizer.h src/moonvit_gpu.cuh src/qwen2_w4a16_gpu.cuh
	$(NVCC) $(NVCCFLAGS) src/locateanything_gpu.cu -o $@ $(LDFLAGS)

clean:
	rm -f locateanything_gpu

.PHONY: all clean
