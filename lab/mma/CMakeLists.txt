# lab/mma - what the tensor-core instructions do on this GPU (mma_probe), how fast they run (mma_rate) and how fast
# under sustained load with random operands (mma_sustain, lever 62).
add_executable(mma_probe mma_probe.cu)
add_executable(mma_rate mma_rate.cu)
add_executable(mma_sustain mma_sustain.cu)
