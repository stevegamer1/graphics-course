#ifndef CSM_RESOLUTION_H_INCLUDED
#define CSM_RESOLUTION_H_INCLUDED

#ifdef __cplusplus

#include <glm/ext/vector_uint2.hpp>
#include <glm/common.hpp>
[[maybe_unused]] const glm::uvec2 SHADOWMAP_RESOLUTION{1024, 1024};  // Approximately full HD screen.

#else

const uvec2 SHADOWMAP_RESOLUTION = ivec2(1024, 1024);

#endif

#endif  // CSM_RESOLUTION_H_INCLUDED