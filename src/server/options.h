// options.h - nibbler's command line: one table of options (options.cpp) from which both the parser and --help are
// made, so an option that is served is listed and the other way round. The Nibbler app reads --help to learn what a
// server knows and passes only that; so only options this engine acts on are listed. The other Nibbler servers' options
// are taken and ignored with a note, so a start script written for them still starts this one.
#pragma once

#include <span>
#include <string>
#include <vector>

#include "src/model/paths.h"
#include "src/server/engine_api.h"
#include "src/server/fake_engine.h"
#include "src/server/server.h"

namespace fp4::server {

struct Options {
    ServerConfig server;
    Settings engine;
    FakeOptions fake;
    model::ModelFlags files;
    bool use_fake = false;             // --fake
    bool plan = false;                 // --plan
    bool help = false;                 // --help, -h
    std::vector<std::string> notes;    // lines for the log: options taken and ignored

    Options();                         // this server's defaults on the machine it is built for
};

// Reads the arguments (without the program's name). False: `err` says which one is wrong and what it takes.
bool parse_options(std::span<const char* const> args, Options& out, std::string& err);

// The text of --help: "nibbler <version> - the Nibbler server for Nemotron Cascade-3", then the options by section.
std::string help_text();

}  // namespace fp4::server
