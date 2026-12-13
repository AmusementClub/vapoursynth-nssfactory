// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <VapourSynth4.h>

namespace nss_vk {

// Borrow the input nodes and return an owned, GPU-resident node. A null
// bypass decodes U16/F16 to float. Otherwise encode the float result and
// share each plane selected by passthrough with the original packed clip.
VSNode* convert_gpu16(VSNode* src, VSNode* bypass, unsigned passthrough, const VSVideoInfo& target,
                      VSCore* core, const VSAPI* api);

}  // namespace nss_vk
