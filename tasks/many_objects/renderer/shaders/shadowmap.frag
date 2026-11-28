#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "csm_resolution.h"

const float SLOPE_BIAS_FACTOR = 1.25f;
const float CONST_BIAS_FACTOR =1.75f;

layout(push_constant) uniform params_t
{
  uint projViewIndex;
} params;

layout (location = 0 ) in VS_OUT
{
  vec3 lNorm;
} vOut;

void main()
{
    vec3 normal = vOut.lNorm;
    normal.z = min(normal.z, -0.01f);  // Normals compression is very brutal sometimes. It's critical that normal.z is negative.
    const float texelRadius = 0.5f * length(vec2(1.0f) / SHADOWMAP_RESOLUTION);
    // Same as tan(acos(-normal.z)) * texelRadius
    const float depthBias = (-sqrt(1 - normal.z * normal.z) / normal.z * SLOPE_BIAS_FACTOR + CONST_BIAS_FACTOR) * texelRadius;
    gl_FragDepth = gl_FragCoord.z + depthBias;
}
