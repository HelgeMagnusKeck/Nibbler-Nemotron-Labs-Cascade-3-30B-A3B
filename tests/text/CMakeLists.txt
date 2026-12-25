# text_tests: the tokenizer against the Hugging Face tokenizers library's ids (golden.bin, written by make_golden.py),
# round trips, the UTF-8 stream, random bytes, the added tokens and speed.
add_executable(text_tests
    text_tests.cpp
    reference_goldens.cpp
    properties.cpp
    speed.cpp
    check.h
    mini_json.h
)
target_link_libraries(text_tests PRIVATE fp4_text)
target_compile_definitions(text_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
