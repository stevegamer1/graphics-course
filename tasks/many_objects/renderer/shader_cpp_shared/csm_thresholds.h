#ifndef CSM_THRESHOLDS_H_INCLUDED
#define CSM_THRESHOLDS_H_INCLUDED

#ifdef __cplusplus

#include <cstdint>
using uint = std::uint32_t;  // NOLINT(readability-identifier-naming)  // clang-tidy shouts at "uint"

#endif

const uint IMAGES_IN_CASCADE = 3;
float shadowMapDistanceThresholds[IMAGES_IN_CASCADE] = {1.0f, 5.0f, 10.0f};

#endif  // CSM_THRESHOLDS_H_INCLUDED