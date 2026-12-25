// devdirs.h - where development builds and tests find the model files when no models root is given: the folder named
// by NIBBLER_MODELS (a models root in the installed layout: qwen4-nvfp4\, dflash2\, w4\dense-nvfp4.safetensors, e.g. an
// installation's %LOCALAPPDATA%\Nibbler\models), else this machine's old development folders. Standard library only,
// so CUDA test files can include it too.
#pragma once

#include <cstdlib>
#include <string>

namespace fp4::model {

// This machine's folders before 2026-12-11 (the model files now live in an installation; set NIBBLER_MODELS). A
// release build (NIBBLER_RELEASE, tools/release/build-release.ps1) has none and ignores NIBBLER_MODELS: it always
// expects <exe dir>\..\models or --models.
#ifndef NIBBLER_RELEASE
inline constexpr bool kDevFolders = true;
#ifndef _WIN32   // Linux: none compiled in, NIBBLER_MODELS or NIBBLER_MODEL_DIR and NIBBLER_DRAFTER_DIR name them
inline constexpr const char* kDevModelDir = "";
inline constexpr const char* kDevDrafterDir = "";
#elif defined(NIBBLER_N1X)   // the Cascade fork's checkpoint, on the N1X and on the RTX 4070 laptop
inline constexpr const char* kDevModelDir = "D:/Models/Xylolabs-Nemotron-Labs-Cascade-3-30B-A3B-NVFP4";
inline constexpr const char* kDevDrafterDir = "D:/Models/latencylabs-Nemotron-Labs-Cascade-3-30B-A3B-DFlash2";
#else
inline constexpr const char* kDevModelDir = "%USERPROFILE%/models/cascade3-nvfp4";
inline constexpr const char* kDevDrafterDir = "%USERPROFILE%/models/latencylabs-Nemotron-Labs-Cascade-3-30B-A3B-DFlash2";
#endif
inline constexpr const char* kDevW4File = "<models>/w4-own-20261209-full/dense-nvfp4.safetensors";
#else
inline constexpr bool kDevFolders = false;
inline constexpr const char* kDevModelDir = "";
inline constexpr const char* kDevDrafterDir = "";
inline constexpr const char* kDevW4File = "";
#endif

// NIBBLER_MODELS + sub, or the old folder when NIBBLER_MODELS is not set (always the old one in a release build).
inline std::string dev_path(const char* sub, const char* old) {
    const char* root = kDevFolders ? std::getenv("NIBBLER_MODELS") : nullptr;
    if (root == nullptr || *root == '\0') return old;
    std::string s(root);
    if (s.back() != '/' && s.back() != '\\') s += '/';
    return s + sub;
}
// NIBBLER_MODEL_DIR: another checkpoint folder alone (e.g. NVIDIA's 4-shard copy), for A/B runs of tests and tools.
inline std::string dev_model_dir() {
    const char* dir = kDevFolders ? std::getenv("NIBBLER_MODEL_DIR") : nullptr;
    return dir != nullptr && *dir != '\0' ? std::string(dir) : dev_path("cascade3-nvfp4", kDevModelDir);
}
// NIBBLER_DRAFTER_DIR: the DFlash 2 drafter's folder alone.
inline std::string dev_drafter_dir() {
    const char* dir = kDevFolders ? std::getenv("NIBBLER_DRAFTER_DIR") : nullptr;
    return dir != nullptr && *dir != '\0' ? std::string(dir)
                                          : dev_path("latencylabs-Nemotron-Labs-Cascade-3-30B-A3B-DFlash2", kDevDrafterDir);
}
inline std::string dev_w4_file() { return dev_path("w4/dense-nvfp4.safetensors", kDevW4File); }
inline bool dev_from_env() { return dev_model_dir() != kDevModelDir; }

}  // namespace fp4::model
