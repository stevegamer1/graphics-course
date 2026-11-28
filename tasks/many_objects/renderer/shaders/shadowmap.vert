#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "unpack_attributes.glsl"


const float INF = 1.0f / 0.0f;

layout(location = 0) in vec4 vPosNorm;

layout(push_constant) uniform params_t
{
  uint projViewIndex;
} params;

layout(binding = 0) readonly buffer DrawParams
{
  mat4 mModel[];
} drawParams;

layout(binding = 1) readonly buffer LightsViewProjMatrices
{
  mat4 matrices[];
} lightsViewProjMatrices;

layout(binding = 2) readonly buffer DrawParamsIndices
{
  uint indices[];
} drawParamsIndices;

layout (location = 0 ) out VS_OUT
{
  vec3 lNorm;
} vOut;


out gl_PerVertex { vec4 gl_Position; };

void main(void)
{
  const mat4 mViewProjModel = lightsViewProjMatrices.matrices[params.projViewIndex] * drawParams.mModel[drawParamsIndices.indices[gl_InstanceIndex]];

  vec4 nonclamped = mViewProjModel * vec4(vPosNorm.xyz, 1.0f);
  nonclamped /= nonclamped.w;
  gl_Position = max(nonclamped, vec4(-INF, -INF, 0.0f, -INF));  // Everything "behind" the light gets put in front of it.

  const vec4 mNorm = vec4(decode_normal(floatBitsToInt(vPosNorm.w)), 0.0f);
  vOut.lNorm = normalize(mat3(transpose(inverse(mViewProjModel))) * mNorm.xyz);
}
