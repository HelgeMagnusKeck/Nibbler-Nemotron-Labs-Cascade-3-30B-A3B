# lab/warm - lever 60: does a bulk L2 prefetch by a few CTAs make a later read run from L2, how fast does it fill, and
# what does it cost a latency-bound kernel beside it.
add_executable(warm warm.cu)
