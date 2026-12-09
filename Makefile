# Build imgbatch with nvcc.
#   make              build bin/imgbatch
#   make ARCH=sm_75   build for a specific GPU architecture
#   make data         download the SIPI image dataset into data/images
#   make run          build, then process data/images with every filter
#   make clean        remove build output

NVCC     ?= nvcc
ARCH     ?=
NVFLAGS  := -O3 -std=c++14 -Isrc -Ithird_party -Xcompiler -Wall
ifneq ($(ARCH),)
NVFLAGS  += -arch=$(ARCH)
endif

BIN      := bin/imgbatch
BUILD    := build
SOURCES  := src/main.cu src/pipeline.cu src/kernels.cu src/image_io.cpp
OBJECTS  := $(patsubst src/%,$(BUILD)/%.o,$(SOURCES))
HEADERS  := $(wildcard src/*.h src/*.cuh)

.PHONY: all clean data run

all: $(BIN)

$(BIN): $(OBJECTS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -o $@ $^

$(BUILD)/%.cu.o: src/%.cu $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVFLAGS) -c -o $@ $<

# stb is third-party code, so its warnings are not ours to fix.
$(BUILD)/image_io.cpp.o: src/image_io.cpp src/image_io.h
	@mkdir -p $(BUILD)
	$(NVCC) -O3 -std=c++14 -Isrc -Ithird_party -c -o $@ $<

data:
	./scripts/get_data.sh

run: $(BIN)
	./run.sh

clean:
	rm -rf $(BUILD) bin
