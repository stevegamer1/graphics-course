#version 450
#extension GL_ARB_separate_shader_objects : enable


layout(location = 0) in vec4 vPos;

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


out gl_PerVertex { vec4 gl_Position; };

void main(void)
{
  const mat4 mModel = drawParams.mModel[drawParamsIndices.indices[gl_InstanceIndex]];
  gl_Position = lightsViewProjMatrices.matrices[params.projViewIndex] * mModel * vec4(vPos.xyz, 1.0f);
}
