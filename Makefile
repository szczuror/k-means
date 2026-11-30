NVCC   ?= nvcc
ARCH   ?= -arch=native
BUILD  ?= build
FLAGS  := -Isrc -O2 -std=c++17 --extended-lambda $(ARCH) -Xcompiler -Wall,-Wextra

SRC := $(wildcard src/core/*.cpp src/cpu/*.cpp src/gpu/*.cu)
HDR := $(wildcard src/*/*.h src/*/*.cuh)

$(BUILD)/KMeans: $(SRC) $(HDR)
	mkdir -p $(BUILD)
	$(NVCC) $(FLAGS) -o $@ $(SRC)

clean:
	rm -f $(BUILD)/KMeans

.PHONY: clean
