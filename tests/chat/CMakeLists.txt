# chat_tests: the encoder against the reference's prompts (cases.json, written by gen_cases.py with jinja2 and the
# tokenizers library), the parser on round trips, hand-made and hostile replies, speed, and the name constraint of a
# forced tool call (call_names_tests.cpp).
add_executable(chat_tests
    chat_tests.cpp
    cases.cpp
    parser_tests.cpp
    speed.cpp
    call_names_tests.cpp
    check.h
)
target_link_libraries(chat_tests PRIVATE fp4_chat)
target_compile_definitions(chat_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
