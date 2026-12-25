# The chat component: Cascade-3's chat format (a chat request to prompt token ids, as chat_template.jinja renders it)
# and the reader of the model's reply (reasoning, answer and tool calls, token by token), and the name constraint of
# a forced tool call (call_names.h). Standard library only.
add_library(fp4_chat STATIC
    encoder.cpp
    parser.cpp
    schema.cpp
    media.cpp
    call_names.cpp
    chat.h
    media.h
    parser.h
    schema.h
    pytext.h
    printable.inc
    hash.h
    call_names.h
)
target_link_libraries(fp4_chat PUBLIC fp4_json fp4_text)
