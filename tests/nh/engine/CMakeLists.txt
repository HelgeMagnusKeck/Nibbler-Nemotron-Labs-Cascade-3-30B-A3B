# tests/nh/engine - nh_rules_tests: what src/nh/engine decides without the GPU: a request's rules (constraint.h: a
# grammar, a forced call's name, drafts cut to them, the redraw of a refused token) and the host tier's books
# (host_tier.h). Needs the tokenizer: the model folder as argument or NIBBLER_MODEL_DIR.
add_executable(nh_rules_tests rules_tests.cpp)
target_link_libraries(nh_rules_tests PRIVATE fp4_nh_rules)
