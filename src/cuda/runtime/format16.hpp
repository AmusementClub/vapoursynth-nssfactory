// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <VapourSynth4.h>

namespace nss_cuda {

// The inputs are borrowed. The caller owns the returned GPU node.
// No bypass: unpack to F32. Otherwise, pack to the original 16-bit format,
// copying the planes selected by passthrough directly from bypass.
VSNode* convert_gpu16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                      VSCore* core, const VSAPI* api);

}  // namespace nss_cuda
