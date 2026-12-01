CXX       := g++
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers
LDFLAGS   := -lvulkan -lpthread
GLSLC     := glslc
GLSLFLAGS := --target-env=vulkan1.3 -O

SHADERS   := $(wildcard shaders/*.comp)
SPVS      := $(SHADERS:.comp=.spv)

.PHONY: all shaders clean

all: shaders olmicro_vk

shaders: $(SPVS)

shaders/%.spv: shaders/%.comp
	$(GLSLC) $(GLSLFLAGS) $< -o $@

olmicro_vk: src/olmicro_vk.cpp src/vk_abi.h
	$(CXX) $(CXXFLAGS) -Isrc src/olmicro_vk.cpp $(LDFLAGS) -o $@

clean:
	rm -f olmicro_vk shaders/*.spv
