#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

#include "unpack_attributes.glsl"


layout(location = 0) in vec4 vPos;

layout(push_constant) uniform params_t
{
  mat4 mProjView;
  vec4 wCamPos;
  uvec2 resolution;
  float camNear;
  float camFar;
} params;

const uint LIGHT_TYPE_POINT = 0;
const uint LIGHT_TYPE_DIRECTIONAL = 1;
const uint LIGHT_TYPE_AMBIENT = 2;

struct Light {
  vec3 center;
  float intensity;
  vec3 color;
  uint padding23_castsShadows1_type8;
};

layout(binding = 0, std140) readonly buffer Lights
{
  Light values[];
} lights;

const uint LIGHT_CASTS_SHADOW_MASK = 0x00000100;
const uint LIGHT_TYPE_MASK         = 0x000000FF;

layout (location = 0 ) out VS_OUT
{
  flat uint instanceIndex;
} vOut;

out gl_PerVertex { vec4 gl_Position; };


const float LIGHT_INVISIBLE_THRESHOLD = 1.0f / 256.0f;  // Highest invisible light intensity.

float pointLightRadius(float intensity) {
  // We know: newIntensity(distance) = intensity / (distance * distance);
  // Light is invisible as soon as newIntensity(distance) < LIGHT_INVISIBLE_THRESHOLD,
  // Equivalent to intensity / (distance * distance) < LIGHT_INVISIBLE_THRESHOLD,
  // Equivalent to distance > sqrt(intensity / LIGHT_INVISIBLE_THRESHOLD);
  return sqrt(intensity / LIGHT_INVISIBLE_THRESHOLD);
}

void main(void)
{
  const uint lightType = lights.values[gl_InstanceIndex].padding23_castsShadows1_type8 & LIGHT_TYPE_MASK;
  
  if (lightType == LIGHT_TYPE_POINT) {
    vec3 center;
    float radius;

    center = lights.values[gl_InstanceIndex].center;
    radius = pointLightRadius(lights.values[gl_InstanceIndex].intensity);
    
    gl_Position = params.mProjView * vec4(vPos.xyz * radius + center, 1.0f);
  } else if (lightType == LIGHT_TYPE_DIRECTIONAL || lightType == LIGHT_TYPE_AMBIENT) {
    // Stretch the sphere so that it becomes a quad.
    gl_Position = vec4(max(vec2(-1.0f), min(vec2(1.0f), vPos.xy * 2.0f)), 0.5f, 1.0f);
  }

  vOut.instanceIndex = gl_InstanceIndex;

}
