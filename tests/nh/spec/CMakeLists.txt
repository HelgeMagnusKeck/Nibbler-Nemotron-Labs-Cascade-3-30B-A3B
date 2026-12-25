# tests/nh/spec - nh_spec_tests: speculation (Model::verify) against plain greedy decoding on the checkpoint: prompt
# lookup drafts with DraftPolicy, then wrong drafts of every length 1..7 (a rollback at every kept count).
add_executable(nh_spec_tests spec_tests.cpp)
target_link_libraries(nh_spec_tests PRIVATE fp4_nh)
