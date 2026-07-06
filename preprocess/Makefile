NVCC ?= nvcc
SM ?= 89

NVCCFLAGS ?= -std=c++14 -O3 -I include -arch=sm_$(SM)

SRC_DIR := src
TOOL_DIR := tools
PROGRAM_DIR := programs

CUDA_COMMON_SRCS := \
	$(SRC_DIR)/CSR.cpp \
	$(SRC_DIR)/matrix_reorder.cpp \
	$(SRC_DIR)/matrix_reorder_cuda.cu

PREPROCESS_SRCS := \
	$(CUDA_COMMON_SRCS) \
	$(SRC_DIR)/matrix_condense.cpp \
	$(TOOL_DIR)/preprocess_main_cuda.cpp

REORDER_SRCS := \
	$(CUDA_COMMON_SRCS) \
	$(TOOL_DIR)/reorder_main_cuda.cpp

TARGETS := \
	$(PROGRAM_DIR)/preprocess_main_cuda \
	$(PROGRAM_DIR)/reorder_main_cuda

all: cuda

cuda: $(TARGETS)

$(PROGRAM_DIR):
	mkdir -p $@

$(PROGRAM_DIR)/preprocess_main_cuda: $(PREPROCESS_SRCS) | $(PROGRAM_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(PREPROCESS_SRCS)

$(PROGRAM_DIR)/reorder_main_cuda: $(REORDER_SRCS) | $(PROGRAM_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(REORDER_SRCS)

clean:
	rm -rf $(PROGRAM_DIR)

.PHONY: all cuda clean
