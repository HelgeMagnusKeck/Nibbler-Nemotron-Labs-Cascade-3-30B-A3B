# make_corpus.py - writes the schema corpus of schema_tests, tests/grammar/schemas/*.json, from the literals below:
# each file is a schema, documents valid by it and documents not. Edit the corpus here, then run it again:
#   python -I tests/grammar/make_corpus.py [output folder]
# (default: the schemas folder beside this file). The written files are checked in; schema_tests reads only them.
import json
import os
import sys

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "schemas")
os.makedirs(out, exist_ok=True)
T, F, N = True, False, None


def obj(props, required=None, extra=False, **kw):
    d = {"type": "object", "properties": props}
    d["required"] = list(props) if required is None else required
    if extra is not None:
        d["additionalProperties"] = extra
    d.update(kw)
    return d


corpus = {}

corpus["openai_user_data"] = {
    "description": "OpenAI structured outputs guide: user data with a pattern and an email format.",
    "schema": obj({
        "name": {"type": "string", "description": "The name of the user"},
        "username": {"type": "string", "description": "The username of the user. Must start with @",
                     "pattern": "^@[a-zA-Z0-9_]+$"},
        "email": {"type": "string", "description": "The email of the user", "format": "email"},
    }),
    "valid": [
        {"name": "Jane Doe", "username": "@jane_doe", "email": "jane.doe@example.com"},
        {"name": "", "username": "@x", "email": "a@b"},
        {"name": "Zoë \"Z\" Ünal\n\t\\", "username": "@Z_9", "email": "z+tag@mail.example.org"},
    ],
    "invalid": [
        {"name": "Jane", "username": "jane", "email": "jane@example.com"},
        {"name": "Jane", "username": "@jane doe", "email": "jane@example.com"},
        {"name": "Jane", "username": "@jane", "email": "not-an-email"},
        {"name": "Jane", "username": "@jane"},
        {"name": "Jane", "username": "@jane", "email": "jane@example.com", "age": 3},
        {"name": 5, "username": "@jane", "email": "jane@example.com"},
    ],
}

corpus["openai_weather"] = {
    "description": "A weather report: a nullable enum and a bounded number.",
    "schema": obj({
        "location": {"type": "string", "description": "City and country e.g. Bogotá, Colombia"},
        "unit": {"type": ["string", "null"], "enum": ["F", "C", None],
                 "description": "Units the temperature will be returned in."},
        "value": {"type": "number", "minimum": -130, "maximum": 130},
    }),
    "valid": [
        {"location": "Bogotá, Colombia", "unit": "C", "value": 18.5},
        {"location": "Paris", "unit": None, "value": -130},
        {"location": "x", "unit": "F", "value": 130},
        {"location": "", "unit": "C", "value": 0},
        {"location": "Oslo", "unit": "C", "value": -0.25},
        {"location": "Lima", "unit": "F", "value": 129.999},
    ],
    "invalid": [
        {"location": "Paris", "unit": "K", "value": 1},
        {"location": "Paris", "unit": "C", "value": 130.5},
        {"location": "Paris", "unit": "C", "value": -131},
        {"location": "Paris", "value": 1},
        {"location": "Paris", "unit": "C", "value": "18"},
    ],
}

step = obj({"explanation": {"type": "string"}, "output": {"type": "string"}})
corpus["openai_math_reasoning"] = {
    "description": "OpenAI structured outputs guide: chain of thought steps.",
    "schema": obj({"steps": {"type": "array", "items": step}, "final_answer": {"type": "string"}}),
    "valid": [
        {"steps": [{"explanation": "Start with 8x + 7 = -23.", "output": "8x + 7 = -23"},
                   {"explanation": "Subtract 7 from both sides.", "output": "8x = -30"},
                   {"explanation": "Divide by 8.", "output": "x = -30 / 8"}],
         "final_answer": "x = -3.75"},
        {"steps": [], "final_answer": ""},
    ],
    "invalid": [
        {"steps": [{"explanation": "a"}], "final_answer": "b"},
        {"steps": "none", "final_answer": "b"},
        {"final_answer": "b"},
        {"steps": [{"explanation": "a", "output": "b", "note": "c"}], "final_answer": "b"},
    ],
}

corpus["openai_research_paper"] = {
    "description": "OpenAI structured outputs guide: research paper extraction.",
    "schema": obj({
        "title": {"type": "string"},
        "authors": {"type": "array", "items": {"type": "string"}},
        "abstract": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
    }),
    "valid": [
        {"title": "Attention Is All You Need", "authors": ["A. Vaswani", "N. Shazeer"],
         "abstract": "The dominant sequence transduction models...", "keywords": ["transformer", "attention"]},
        {"title": "", "authors": [], "abstract": "", "keywords": []},
    ],
    "invalid": [
        {"title": "T", "authors": "A", "abstract": "", "keywords": []},
        {"title": "T", "authors": [1], "abstract": "", "keywords": []},
        {"title": "T", "authors": [], "abstract": ""},
    ],
}

corpus["openai_ui_recursive"] = {
    "description": "OpenAI structured outputs guide: a recursive UI tree (items refer to the root).",
    "schema": obj({
        "type": {"type": "string", "description": "The type of the UI component",
                 "enum": ["div", "button", "header", "section", "field", "form"]},
        "label": {"type": "string", "description": "The label of the UI component, used for buttons or form fields"},
        "children": {"type": "array", "description": "Nested UI components", "items": {"$ref": "#"}},
        "attributes": {"type": "array", "items": obj({"name": {"type": "string"}, "value": {"type": "string"}})},
    }),
    "valid": [
        {"type": "form", "label": "User Profile Form", "children": [
            {"type": "div", "label": "", "children": [
                {"type": "field", "label": "First Name", "children": [],
                 "attributes": [{"name": "type", "value": "text"}, {"name": "name", "value": "firstName"}]}],
             "attributes": []},
            {"type": "button", "label": "Submit", "children": [], "attributes": [{"name": "type", "value": "submit"}]}],
         "attributes": []},
        {"type": "div", "label": "x", "children": [], "attributes": []},
    ],
    "invalid": [
        {"type": "span", "label": "x", "children": [], "attributes": []},
        {"type": "div", "label": "x", "children": [{"type": "div", "label": "y", "children": []}], "attributes": []},
        {"type": "div", "label": "x", "children": [], "attributes": [{"name": "a", "value": "b", "c": "d"}]},
    ],
}

corpus["openai_content_compliance"] = {
    "description": "OpenAI structured outputs guide: content moderation with nullable fields.",
    "schema": obj({
        "is_violating": {"type": "boolean", "description": "Indicates if the content is violating guidelines"},
        "category": {"type": ["string", "null"], "description": "Type of violation, if the content is violating "
                     "guidelines. Null otherwise.", "enum": ["violence", "sexual", "self_harm", None]},
        "explanation_if_violating": {"type": ["string", "null"],
                                     "description": "Explanation of why the content is violating"},
    }),
    "valid": [
        {"is_violating": False, "category": None, "explanation_if_violating": None},
        {"is_violating": True, "category": "violence", "explanation_if_violating": "Threatens harm."},
    ],
    "invalid": [
        {"is_violating": "no", "category": None, "explanation_if_violating": None},
        {"is_violating": True, "category": "spam", "explanation_if_violating": None},
        {"is_violating": True, "category": None, "explanation_if_violating": 3},
    ],
}

corpus["openai_anyof_item"] = {
    "description": "OpenAI structured outputs guide: anyOf of two object shapes.",
    "schema": obj({"item": {"anyOf": [
        obj({"name": {"type": "string", "description": "The name of the user"},
             "age": {"type": "number", "description": "The age of the user"}},
            description="The user object to insert into the database"),
        obj({"number": {"type": "string", "description": "The number of the address. Eg. for 123 main st, this would be 123"},
             "street": {"type": "string", "description": "The street name. Eg. for 123 main st, this would be main st"},
             "city": {"type": "string", "description": "The city of the address"}},
            description="The address object to insert into the database"),
    ]}}),
    "valid": [
        {"item": {"name": "Ada", "age": 36}},
        {"item": {"name": "Bob", "age": 2.5e-3}},
        {"item": {"number": "221B", "street": "Baker Street", "city": "London"}},
    ],
    "invalid": [
        {"item": {"name": "Ada"}},
        {"item": {"name": "Ada", "age": 36, "city": "x"}},
        {"item": {"number": 221, "street": "a", "city": "b"}},
        {"item": None},
    ],
}

corpus["openai_defs_steps"] = {
    "description": "OpenAI structured outputs guide: steps through $defs.",
    "schema": {
        "type": "object",
        "properties": {"steps": {"type": "array", "items": {"$ref": "#/$defs/step"}},
                       "final_answer": {"type": "string"}},
        "$defs": {"step": step},
        "required": ["steps", "final_answer"],
        "additionalProperties": False,
    },
    "valid": [
        {"steps": [{"explanation": "e", "output": "o"}], "final_answer": "f"},
    ],
    "invalid": [
        {"steps": [{"output": "o"}], "final_answer": "f"},
    ],
}

corpus["openai_linked_list"] = {
    "description": "OpenAI structured outputs guide: a linked list through a recursive $defs entry.",
    "schema": {
        "type": "object",
        "properties": {"linked_list": {"$ref": "#/$defs/linked_list_node"}},
        "$defs": {"linked_list_node": {
            "type": "object",
            "properties": {"value": {"type": "number"},
                           "next": {"anyOf": [{"$ref": "#/$defs/linked_list_node"}, {"type": "null"}]}},
            "additionalProperties": False,
            "required": ["next", "value"]}},
        "additionalProperties": False,
        "required": ["linked_list"],
    },
    "valid": [
        {"linked_list": {"value": 1, "next": {"value": 2, "next": {"value": 3, "next": None}}}},
        {"linked_list": {"value": -1.5, "next": None}},
    ],
    "invalid": [
        {"linked_list": {"value": 1}},
        {"linked_list": {"value": 1, "next": {"value": "2", "next": None}}},
        {"linked_list": None},
    ],
}

corpus["tree_definitions"] = {
    "description": "A file tree through draft-07 definitions, the root itself a $ref.",
    "schema": {
        "definitions": {"node": obj({
            "name": {"type": "string", "minLength": 1},
            "size": {"type": "integer", "minimum": 0},
            "children": {"type": "array", "items": {"$ref": "#/definitions/node"}, "maxItems": 8}})},
        "$ref": "#/definitions/node",
    },
    "valid": [
        {"name": "src", "size": 0, "children": [{"name": "main.cpp", "size": 1024, "children": []},
                                                 {"name": "lib", "size": 0, "children": [
                                                     {"name": "a.h", "size": 12, "children": []}]}]},
        {"name": "x", "size": 99999999999, "children": []},
    ],
    "invalid": [
        {"name": "", "size": 0, "children": []},
        {"name": "a", "size": -1, "children": []},
        {"name": "a", "size": 1.5, "children": []},
        {"name": "a", "size": 1, "children": [{"name": "b", "size": 1, "children": []}] * 9},
    ],
}

corpus["enums_mixed"] = {
    "description": "enum and const of every kind, filtered by type and the other keywords.",
    "schema": obj({
        "color": {"enum": ["red", "green", "blue"]},
        "level": {"enum": [1, 2, 3, "max", None, True]},
        "fixed": {"const": "v1"},
        "answer": {"type": "integer", "enum": [1, 2.0, 3.5, "x"]},
        "ratio": {"const": 0.5},
        "pair": {"enum": [[1, 2], {"a": None}]},
        "tag": {"type": "string", "enum": ["a", "bb", "ccc"], "maxLength": 2},
        "quote": {"enum": ["say \"hi\"", "back\\slash", "tab\there", "ünï"]},
    }),
    "valid": [
        {"color": "red", "level": 1, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a",
         "quote": "say \"hi\""},
        {"color": "blue", "level": None, "fixed": "v1", "answer": 2.0, "ratio": 0.5, "pair": {"a": None},
         "tag": "bb", "quote": "ünï"},
        {"color": "green", "level": "max", "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a",
         "quote": "tab\there"},
        {"color": "green", "level": True, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a",
         "quote": "back\\slash"},
    ],
    "invalid": [
        {"color": "yellow", "level": 1, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 4, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": False, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v2", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v1", "answer": 3.5, "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v1", "answer": "x", "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v1", "answer": 1, "ratio": 1, "pair": [1, 2], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [2, 1], "tag": "a", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "ccc", "quote": "ünï"},
        {"color": "red", "level": 1, "fixed": "v1", "answer": 1, "ratio": 0.5, "pair": [1, 2], "tag": "a", "quote": "say hi"},
    ],
}

corpus["arrays_bounds"] = {
    "description": "Arrays with size bounds, tuples (prefixItems, items false) and nesting.",
    "schema": obj({
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        "point": {"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}], "items": False,
                  "minItems": 2},
        "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2,
                                              "maxItems": 2}, "maxItems": 4},
        "record": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}],
                   "items": {"type": "boolean"}, "maxItems": 4},
        "anything": {"type": "array"},
        "unique_off": {"type": "array", "items": {"enum": ["a", "b"]}, "uniqueItems": False},
    }),
    "valid": [
        {"tags": ["a"], "point": [1, 2.5], "matrix": [], "record": [], "anything": [], "unique_off": []},
        {"tags": ["a", "b", "c"], "point": [-1, 0], "matrix": [[1, 2], [3, 4], [5, 6], [7, 8]],
         "record": ["x", 1, True, False], "anything": [1, "a", None, {"k": []}, [[]]], "unique_off": ["a", "a", "b"]},
        {"tags": ["only"], "point": [0.5, 1e20], "matrix": [[0, -1]], "record": ["x"], "anything": [True],
         "unique_off": ["b"]},
    ],
    "invalid": [
        {"tags": [], "point": [1, 2], "matrix": [], "record": [], "anything": [], "unique_off": []},
        {"tags": ["a", "b", "c", "d"], "point": [1, 2], "matrix": [], "record": [], "anything": [], "unique_off": []},
        {"tags": ["a"], "point": [1], "matrix": [], "record": [], "anything": [], "unique_off": []},
        {"tags": ["a"], "point": [1, 2, 3], "matrix": [], "record": [], "anything": [], "unique_off": []},
        {"tags": ["a"], "point": [1, 2], "matrix": [[1]], "record": [], "anything": [], "unique_off": []},
        {"tags": ["a"], "point": [1, 2], "matrix": [], "record": ["x", 1, True, False, True], "anything": [],
         "unique_off": []},
        {"tags": ["a"], "point": [1, 2], "matrix": [], "record": [1], "anything": [], "unique_off": []},
        {"tags": ["a"], "point": [1, 2], "matrix": [], "record": ["x", "y"], "anything": [], "unique_off": []},
        {"tags": ["a"], "point": [1, 2], "matrix": [], "record": [], "anything": {}, "unique_off": []},
        {"tags": ["a"], "point": [1, 2], "matrix": [], "record": [], "anything": [], "unique_off": ["c"]},
    ],
}

fmt_props = {
    "date": {"type": "string", "format": "date"},
    "time": {"type": "string", "format": "time"},
    "when": {"type": "string", "format": "date-time"},
    "duration": {"type": "string", "format": "duration"},
    "email": {"type": "string", "format": "email"},
    "host": {"type": "string", "format": "hostname"},
    "ipv4": {"type": "string", "format": "ipv4"},
    "ipv6": {"type": "string", "format": "ipv6"},
    "id": {"type": "string", "format": "uuid"},
    "link": {"type": "string", "format": "uri"},
    "ref": {"type": "string", "format": "uri-reference"},
    "pointer": {"type": "string", "format": "json-pointer"},
    "rel": {"type": "string", "format": "relative-json-pointer"},
}
corpus["formats"] = {
    "description": "Every supported string format, each property optional.",
    "schema": obj(fmt_props, required=[]),
    "valid": [
        {"date": "2024-02-29", "time": "23:59:59Z", "when": "2026-12-22T08:30:00.123+01:00",
         "duration": "P1Y2M3DT4H5M6S", "email": "ops@nibbler.dev", "host": "api.example.com", "ipv4": "<lan-address>",
         "ipv6": "2001:db8::1", "id": "123e4567-e89b-12d3-a456-426614174000",
         "link": "https://example.com/path?q=1#frag", "ref": "../a/b?c#d", "pointer": "/a~1b/0", "rel": "1/a"},
        {"date": "2000-02-29", "time": "00:00:00-05:30", "when": "1999-12-31T23:59:59Z", "duration": "P3W",
         "email": "a.b@c", "host": "localhost", "ipv4": "0.0.0.0", "ipv6": "::ffff:192.0.2.1",
         "id": "123E4567-E89B-12D3-A456-426614174000", "link": "urn:isbn:0451450523", "ref": "", "pointer": "",
         "rel": "0#"},
        {"duration": "PT36H", "ipv6": "::", "link": "mailto:jane@example.com", "ref": "http://h:8080/p"},
        {},
    ],
    "invalid": [
        {"date": "2023-02-29"}, {"date": "2024-13-01"}, {"date": "24-01-01"},
        {"time": "24:00:00Z"}, {"time": "12:00:00"}, {"time": "12:60:00Z"},
        {"when": "2026-12-22 08:30:00Z"}, {"when": "2026-12-22"},
        {"duration": "P"}, {"duration": "PT"}, {"duration": "P1H"}, {"duration": "P1W2D"},
        {"email": "@example.com"}, {"email": "a@-b.com"}, {"email": "a..b@c.com"},
        {"host": "-bad.com"}, {"host": "a..b"},
        {"ipv4": "256.1.1.1"}, {"ipv4": "01.2.3.4"}, {"ipv4": "1.2.3"},
        {"ipv6": "1:2:3:4:5:6:7:8:9"}, {"ipv6": "1::2::3"}, {"ipv6": "12345::1"},
        {"id": "123e4567e89b12d3a456426614174000"},
        {"link": "no scheme"}, {"link": "/relative"},
        {"pointer": "a/b"}, {"pointer": "/a~2"},
        {"rel": "01/a"}, {"rel": "/a"},
    ],
}

corpus["patterns"] = {
    "description": "ECMAScript patterns: anchored, free, groups, alternation, escapes; each property optional.",
    "schema": obj({
        "color": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"},
        "version": {"type": "string", "pattern": "^v?(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$"},
        "phone": {"type": "string", "pattern": "^\\+?[1-9]\\d{1,14}$"},
        "slug": {"type": "string", "pattern": "^[a-z0-9]+(?:-[a-z0-9]+)*$"},
        "nonblank": {"type": "string", "pattern": "\\S"},
        "code": {"type": "string", "pattern": "^[A-Z]{3}-\\d{4}$"},
        "contains_api": {"type": "string", "pattern": "api"},
        "word_or_num": {"type": "string", "pattern": "^(?:[A-Za-z]+|\\d+)$"},
        "quoted": {"type": "string", "pattern": "^\"[^\"]*\"$"},
        "named": {"type": "string", "pattern": "^(?<year>\\d{4})-(?<rest>[^\\s]+)$"},
        "starts": {"type": "string", "pattern": "^ab|cd$"},
    }, required=[]),
    "valid": [
        {"color": "#1a2B3c", "version": "v1.20.3", "phone": "+4917612345678", "slug": "my-post-42",
         "nonblank": "  x ", "code": "ABC-1234", "contains_api": "rapid", "word_or_num": "Hello",
         "quoted": "\"hi there\"", "named": "2026-dec", "starts": "abacus"},
        {"version": "0.0.0", "phone": "12", "slug": "a", "nonblank": "\u00e9", "contains_api": "api",
         "word_or_num": "007", "quoted": "\"\"", "starts": "the cd"},
        {},
    ],
    "invalid": [
        {"color": "#12345"}, {"color": "123456"}, {"version": "1.02.3"}, {"version": "v1.2"},
        {"phone": "+0123"}, {"phone": "1"}, {"slug": "a--b"}, {"slug": "-a"},
        {"nonblank": "  \t "}, {"nonblank": ""}, {"code": "AB-1234"}, {"contains_api": "apx"},
        {"word_or_num": "abc123"}, {"quoted": "\"a\"b\""}, {"named": "26-x"}, {"named": "2026-a b"},
        {"starts": "xab"},
    ],
}

corpus["numbers"] = {
    "description": "Integer and number bounds (exclusive, fractional, draft-04 booleans) and multipleOf.",
    "schema": obj({
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "temp": {"type": "number", "exclusiveMinimum": -273.15, "maximum": 1000},
        "pct": {"type": "number", "minimum": 0, "maximum": 1},
        "step5": {"type": "integer", "multipleOf": 5, "minimum": -20, "maximum": 100},
        "cents": {"type": "number", "multipleOf": 0.01, "minimum": 0},
        "big": {"type": "integer", "minimum": 1000000, "exclusiveMaximum": 10000000000},
        "neg": {"type": "integer", "maximum": -1},
        "odd_bounds": {"type": "integer", "minimum": 2.5, "maximum": 7.5},
        "any_int": {"type": "integer"},
        "any_num": {"type": "number"},
        "half": {"type": "integer", "multipleOf": 0.5},
        "draft4": {"type": "number", "minimum": 0, "exclusiveMinimum": True, "maximum": 10,
                   "exclusiveMaximum": True},
        "dozen": {"type": "number", "multipleOf": 12, "exclusiveMinimum": 0, "maximum": 1000},
    }, required=[]),
    "valid": [
        {"age": 0, "temp": -273.14, "pct": 0.5, "step5": -20, "cents": 19.99, "big": 1000000, "neg": -1,
         "odd_bounds": 3, "any_int": -0, "any_num": 1.5e10, "half": 7, "draft4": 0.001, "dozen": 12},
        {"age": 150, "temp": 1000, "pct": 1, "step5": 95, "cents": 0, "big": 9999999999, "neg": -12345,
         "odd_bounds": 7, "any_int": 123456789012345678901234567890, "any_num": 1e-05, "half": -3,
         "draft4": 9.999, "dozen": 996},
        {"temp": 0.0001, "pct": 0, "step5": 0, "cents": 0.5, "any_num": -0.0},
    ],
    "invalid": [
        {"age": -1}, {"age": 151}, {"age": 1.5}, {"temp": -273.15}, {"temp": -300}, {"pct": 1.01},
        {"step5": 7}, {"step5": 105}, {"cents": 0.001}, {"cents": -1}, {"big": 999999}, {"big": 10000000000},
        {"neg": 0}, {"odd_bounds": 2}, {"odd_bounds": 8}, {"any_int": 1.5}, {"draft4": 0}, {"draft4": 10},
        {"dozen": 0}, {"dozen": 1008}, {"dozen": 13},
    ],
}

corpus["optional_props"] = {
    "description": "Optional properties and additional ones (absent, a schema), keys after the declared ones.",
    "schema": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "meta": {"type": "object", "properties": {"source": {"type": "string"}},
                     "additionalProperties": {"type": "integer"}},
            "flags": {"type": "object", "additionalProperties": {"type": "boolean"}},
            "note": {"type": "string"},
        },
        "required": ["id"],
    },
    "valid": [
        {"id": "a"},
        {"id": "a", "note": "n"},
        {"id": "a", "meta": {"source": "s", "count": 3, "x": -1}, "flags": {"on": True, "off": False}, "note": "",
         "extra": [1, {"y": None}], "another": "z"},
        {"id": "a", "meta": {}, "flags": {}},
        {"id": "a", "ids": 1},
        {"id": "a", "i": 2, "notes": 3, "": 4, "n\u00f6te": 5, "quote\"key": 6},
    ],
    "invalid": [
        {}, {"id": 1}, {"id": "a", "meta": {"source": "s", "count": "3"}}, {"id": "a", "flags": {"on": 1}},
        {"id": "a", "meta": {"source": 5}},
    ],
}

corpus["allof_merge"] = {
    "description": "allOf over $refs, a $ref with sibling keywords, and allOf distributed over anyOf.",
    "strict": True,
    "schema": {
        "$defs": {
            "base": {"type": "object", "properties": {"id": {"type": "integer", "minimum": 1},
                                                      "name": {"type": "string"}}, "required": ["id"]},
            "named": {"properties": {"name": {"minLength": 1}}, "required": ["name"]},
        },
        "allOf": [
            {"$ref": "#/$defs/base"},
            {"$ref": "#/$defs/named"},
            {"properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "contact": {
                    "allOf": [{"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]}],
                    "anyOf": [
                        {"properties": {"kind": {"const": "email"}, "address": {"type": "string", "format": "email"}},
                         "required": ["address"]},
                        {"properties": {"kind": {"const": "phone"},
                                        "number": {"type": "string", "pattern": "^\\+?[0-9]{3,15}$"}},
                         "required": ["number"]}]},
                "owner": {"$ref": "#/$defs/base", "required": ["name"]},
            }},
        ],
    },
    "valid": [
        {"id": 1, "name": "x"},
        {"id": 2, "name": "y", "tags": ["a"], "contact": {"kind": "email", "address": "a@b.co"},
         "owner": {"id": 3, "name": "z"}},
        {"id": 2, "name": "y", "contact": {"kind": "phone", "number": "+4912345"}},
    ],
    "invalid": [
        {"name": "x"}, {"id": 0, "name": "x"}, {"id": 1, "name": ""}, {"id": 1},
        {"id": 1, "name": "x", "owner": {"id": 3}},
        {"id": 1, "name": "x", "contact": {"kind": "email", "number": "+49123"}},
        {"id": 1, "name": "x", "contact": {"kind": "fax", "number": "123"}},
    ],
}

corpus["order"] = {
    "description": "A realistic order: nested objects, sku patterns, bounded quantities, prices in cents.",
    "schema": obj({
        "order_id": {"type": "string", "pattern": "^ORD-[0-9]{6}$"},
        "customer": obj({"name": {"type": "string", "minLength": 1, "maxLength": 100},
                         "email": {"type": "string", "format": "email"},
                         "phone": {"type": ["string", "null"]}}),
        "items": {"type": "array", "minItems": 1, "maxItems": 50, "items": obj({
            "sku": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{4}$"},
            "quantity": {"type": "integer", "minimum": 1, "maximum": 999},
            "unit_price": {"type": "number", "minimum": 0, "multipleOf": 0.01}})},
        "status": {"type": "string", "enum": ["pending", "paid", "shipped", "delivered", "cancelled"]},
        "shipping": {"anyOf": [obj({"street": {"type": "string"}, "city": {"type": "string"},
                                    "postal_code": {"type": "string", "pattern": "^[0-9]{5}$"},
                                    "country": {"type": "string", "enum": ["DE", "AT", "CH", "US"]}}),
                               {"type": "null"}]},
        "placed_at": {"type": "string", "format": "date-time"},
        "notes": {"type": ["string", "null"], "maxLength": 500},
    }),
    "valid": [
        {"order_id": "ORD-004211", "customer": {"name": "Erika Mustermann", "email": "erika@example.de",
                                               "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 2, "unit_price": 19.99},
                   {"sku": "ZZ-0001", "quantity": 999, "unit_price": 0}],
         "status": "paid", "shipping": {"street": "Hauptstr. 1", "city": "Berlin", "postal_code": "10115",
                                        "country": "DE"},
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000000", "customer": {"name": "X", "email": "x@y.z", "phone": "+1 555 0100"},
         "items": [{"sku": "CD-9999", "quantity": 1, "unit_price": 1250.5}], "status": "pending", "shipping": None,
         "placed_at": "2026-01-01T00:00:00.5-08:00", "notes": "Leave at the door."},
    ],
    "invalid": [
        {"order_id": "ORD-42", "customer": {"name": "X", "email": "x@y.z", "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 1, "unit_price": 1}], "status": "paid", "shipping": None,
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000001", "customer": {"name": "", "email": "x@y.z", "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 1, "unit_price": 1}], "status": "paid", "shipping": None,
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000001", "customer": {"name": "X", "email": "x@y.z", "phone": None},
         "items": [], "status": "paid", "shipping": None, "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000001", "customer": {"name": "X", "email": "x@y.z", "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 0, "unit_price": 1}], "status": "paid", "shipping": None,
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000001", "customer": {"name": "X", "email": "x@y.z", "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 1, "unit_price": 1.005}], "status": "paid", "shipping": None,
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000001", "customer": {"name": "X", "email": "x@y.z", "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 1, "unit_price": 1}], "status": "lost", "shipping": None,
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
        {"order_id": "ORD-000001", "customer": {"name": "X", "email": "x@y.z", "phone": None},
         "items": [{"sku": "AB-1234", "quantity": 1, "unit_price": 1}], "status": "paid",
         "shipping": {"street": "a", "city": "b", "postal_code": "1234", "country": "DE"},
         "placed_at": "2026-12-22T10:15:00Z", "notes": None},
    ],
}

corpus["code_review"] = {
    "description": "A code review an agent writes: findings with severities, nullable suggestions, a confidence.",
    "schema": obj({
        "summary": {"type": "string"},
        "verdict": {"type": "string", "enum": ["approve", "request_changes", "comment"]},
        "findings": {"type": "array", "maxItems": 20, "items": obj({
            "file": {"type": "string", "minLength": 1},
            "line": {"type": "integer", "minimum": 1},
            "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            "message": {"type": "string"},
            "suggestion": {"type": ["string", "null"]}})},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    }),
    "valid": [
        {"summary": "One off-by-one.", "verdict": "request_changes",
         "findings": [{"file": "src/a.cpp", "line": 42, "severity": "high", "message": "i <= n reads past the end",
                       "suggestion": "for (size_t i = 0; i < n; ++i)"}], "confidence": 0.9},
        {"summary": "", "verdict": "approve", "findings": [], "confidence": 1},
    ],
    "invalid": [
        {"summary": "", "verdict": "lgtm", "findings": [], "confidence": 1},
        {"summary": "", "verdict": "approve", "findings": [{"file": "", "line": 1, "severity": "low",
                                                              "message": "", "suggestion": None}], "confidence": 1},
        {"summary": "", "verdict": "approve", "findings": [], "confidence": 1.5},
    ],
}

corpus["strings_lengths"] = {
    "description": "String lengths in code points, alone and beside patterns.",
    "schema": obj({
        "short": {"type": "string", "maxLength": 5},
        "exact": {"type": "string", "minLength": 3, "maxLength": 3},
        "long_enough": {"type": "string", "minLength": 2},
        "code": {"type": "string", "minLength": 2, "maxLength": 4, "pattern": "^[a-z]+$"},
        "prefixed": {"type": "string", "maxLength": 6, "pattern": "^id-[0-9]*$"},
    }, required=[]),
    "valid": [
        {"short": "", "exact": "abc", "long_enough": "ab", "code": "ab", "prefixed": "id-"},
        {"short": "ü😀\"\\\n", "exact": "😀😀😀", "long_enough": "a very long string indeed", "code": "abcd",
         "prefixed": "id-123"},
    ],
    "invalid": [
        {"short": "123456"}, {"exact": "ab"}, {"exact": "abcd"}, {"long_enough": "a"}, {"code": "a"},
        {"code": "abcde"}, {"code": "AB"}, {"prefixed": "id-1234"},
    ],
}

corpus["any_value"] = {
    "description": "The empty schema: any JSON value.",
    "schema": {},
    "valid": [1, -2.5e-3, "text", None, True, [], {}, {"a": [1, {"b": None}], "c": "\u00e9\n"}, [[[[]]]]],
    "invalid": [],
}

corpus["any_object"] = {
    "description": "type object alone: any JSON object (response_format json_object).",
    "schema": {"type": "object"},
    "valid": [{}, {"a": 1}, {"nested": {"list": [1, 2, {"x": "y"}]}, "z": None}],
    "invalid": [[], "x", 1, None],
}

corpus["nonstrict_features"] = {
    "description": "Keywords the compiler cannot write, compiled without strict: the grammar is looser there.",
    "strict": False,
    "schema": {
        "type": "object",
        "properties": {
            "a": {"type": "string", "not": {"const": "x"}},
            "b": {"type": "array", "items": {"type": "integer"}, "uniqueItems": True, "contains": {"const": 1}},
            "c": {"type": "string", "format": "idn-email"},
            "d": {"type": "integer", "multipleOf": 0.3},
            "e": {"type": "object", "patternProperties": {"^x": {"type": "integer"}}},
            "f": {"type": "string", "pattern": "(?=a)a"},
        },
        "required": ["a"],
        "additionalProperties": False,
    },
    "valid": [
        {"a": "y"},
        {"a": "y", "b": [1, 2], "c": "ü@ü.de", "d": 3, "e": {"x1": 1, "y": "z"}, "f": "a"},
    ],
    "invalid": [
        {"b": [1]},
        {"a": 1},
        {"a": "y", "b": ["1"]},
    ],
}

for name, entry in corpus.items():
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, indent=2, ensure_ascii=False))
        f.write("\n")
print(len(corpus), "files")
