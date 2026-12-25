# The grammar component (structured output, README.md): GBNF compiled into token masks over Cascade-3's vocabulary, JSON
# schemas and tool calls written as GBNF. Standard library only; the vocabulary comes from fp4_chat's TokenIndex.
add_library(fp4_grammar STATIC
    gbnf.cpp
    json_schema.cpp
    tool_calls.cpp
    constraint.h
    gbnf.h
    json_schema.h
    tool_calls.h
    gbnf_parse.cpp
    gbnf_parse.h
    gbnf_fsm.cpp
    gbnf_fsm.h
    gbnf_vocab.cpp
    gbnf_vocab.h
    gbnf_mask.cpp
    gbnf_mask.h
    gbnf_state.cpp
    gbnf_state.h
    gbnf_expand.h
    gbnf_writer.cpp
    gbnf_writer.h
    schema_compiler.h
    schema_guard.cpp
    schema_guard.h
    schema_numbers.cpp
    schema_numbers.h
    schema_regex.cpp
    schema_regex.h
)
target_link_libraries(fp4_grammar PUBLIC fp4_chat fp4_json fp4_text)
