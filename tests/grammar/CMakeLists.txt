# gbnf_tests: the GBNF engine (gbnf.h) on the real vocabulary: parse errors, recognition, every fill against the
# reference matcher gbnf_ref.h, rollback, special tokens and UTF-8, and the speed of compile / fill / accept / rollback.
add_executable(gbnf_tests
    gbnf_tests.cpp
    gbnf_ref.h
)
target_link_libraries(gbnf_tests PRIVATE fp4_grammar)
# schema_tests: the JSON schema compiler against the reference recognizer (gbnf_oracle) and a validator of its own
# (schema_check), over the corpus in schemas/.
add_executable(schema_tests
    schema_tests.cpp
    gbnf_oracle.cpp
    gbnf_oracle.h
    schema_check.cpp
    schema_check.h
)
target_link_libraries(schema_tests PRIVATE fp4_grammar)
target_compile_definitions(schema_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
# toolgrammar_tests: the tool-call grammar against the reply parser (src/chat): random and hostile calls read back
# exactly, whole answers of min..max calls. Needs the tokenizer: the model folder as argument or NIBBLER_MODEL_DIR.
add_executable(toolgrammar_tests
    toolgrammar_tests.cpp
    tool_set.h
    gbnf_oracle.cpp
    gbnf_oracle.h
    schema_check.cpp
    schema_check.h
)
target_link_libraries(toolgrammar_tests PRIVATE fp4_grammar)
# grammar_cross_tests: the engine (gbnf.h) against the reference recognizer (gbnf_oracle) on the grammars the server
# writes (the corpus as response_format, any JSON, the tool grammars of tool_set.h): every id at every state of random
# paths, finished texts against schema_check and chat::Parser; and each grammar's compile and fill cost.
add_executable(grammar_cross_tests
    grammar_cross_tests.cpp
    gbnf_oracle.cpp
    gbnf_oracle.h
    schema_check.cpp
    schema_check.h
    tool_set.h
)
target_link_libraries(grammar_cross_tests PRIVATE fp4_grammar)
target_compile_definitions(grammar_cross_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
