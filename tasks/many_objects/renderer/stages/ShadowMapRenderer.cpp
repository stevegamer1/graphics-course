#include "csm_thresholds.h"
#include "csm_resolution.h"
#include "ShadowMapRenderer.hpp"
#include "BufferWithSize.hpp"
#include "GBufferLightResolver.hpp"
#include "etna/Assert.hpp"
#include "etna/Buffer.hpp"
#include "etna/DescriptorSet.hpp"
#include "etna/Etna.hpp"
#include "etna/GlobalContext.hpp"
#include "etna/Image.hpp"
#include "etna/PipelineManager.hpp"
#include "etna/RenderTargetStates.hpp"
#include "etna/ShaderProgram.hpp"
#include "scene/SceneManager.hpp"
#include "vulkan/vulkan.hpp"
#include <glm/common.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/fwd.hpp>
#include <glm/matrix.hpp>
#include <limits>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_enums.hpp>
#include <vulkan/vulkan_structs.hpp>


ShadowMapRenderer::ShadowMapRenderer()
  : oneShotCommands{etna::get_context().createOneShotCmdMgr()}
  , transferHelper(etna::BlockingTransferHelper::CreateInfo{ .stagingSize = 1024 })
{
}

void ShadowMapRenderer::createPipeline() {
  etna::VertexShaderInputDescription sceneVertexInputDesc{
    .bindings = {etna::VertexShaderInputDescription::Binding{
      .byteStreamDescription = etna::VertexByteStreamFormatDescription{
        .stride = sizeof(SceneManager::Vertex),
        .attributes={{
          .format=vk::Format::eR32G32B32A32Sfloat,
          .offset=0
        }}
      },
    }},
  };

  pipeline = etna::get_context().getPipelineManager().createGraphicsPipeline(
    PROGRAM_NAME,
    etna::GraphicsPipeline::CreateInfo{
      .vertexShaderInput = sceneVertexInputDesc,
      .rasterizationConfig =
        vk::PipelineRasterizationStateCreateInfo{
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eBack,
          .frontFace = vk::FrontFace::eCounterClockwise,
          .lineWidth = 1.f,
        },
      .blendingConfig = {
        .attachments ={},
        .logicOp = {}
      },
      .fragmentShaderOutput =
        {
          .depthAttachmentFormat = DEPTH_FORMAT
        },
    });
}

void ShadowMapRenderer::loadShader() {
  etna::create_program(
    PROGRAM_NAME,
    {
      MANY_OBJECTS_RENDERER_SHADERS_ROOT "shadowmap.frag.spv",
      MANY_OBJECTS_RENDERER_SHADERS_ROOT "shadowmap.vert.spv"
    }
  );
}

float ShadowMapRenderer::distanceToDepth(float dist, float cam_near, float cam_far) {
  // For glm::PerspectiveRH_ZO
  return (cam_near - dist) * cam_far / (dist * (cam_near - cam_far));
}

ShadowMapRenderer::DepthThresholdsPair ShadowMapRenderer::getDepthThresholds(size_t image_index, float cam_near, float cam_far) {
  return {
    .minShadowMapDepth = (image_index == 0) ? 0.0f : distanceToDepth(shadowMapDistanceThresholds[image_index - 1], cam_near, cam_far),
    .maxShadowMapDepth = distanceToDepth(shadowMapDistanceThresholds[image_index], cam_near, cam_far)
  };
}

glm::mat4x4 ShadowMapRenderer::createViewProjMatrix(
  const GBufferLightResolver::Light& light,
  const std::array<glm::vec4, 8>& camera_subfrustum_corners
) {
  ETNA_VERIFYF(light.getType() == GBufferLightResolver::Light::LightType::Directional, "Sorry, no shadows for non-directional lights");
  glm::vec3 up = abs(light.posAndIntensity.y) <= abs(light.posAndIntensity.x) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
  glm::mat4x4 viewMatrix = glm::lookAtRH(glm::vec3(light.posAndIntensity), glm::vec3(0.0f), up);
  glm::vec4 min = glm::vec4(std::numeric_limits<float>::infinity());
  glm::vec4 max = glm::vec4(-std::numeric_limits<float>::infinity());
  for (int i = 0; i < 8; ++i) {
    glm::vec4 corner = viewMatrix * camera_subfrustum_corners[i];
    corner /= corner.w;
    min = glm::min(min, corner);
    max = glm::max(max, corner);
  }
  
  glm::mat4x4 projMatrix = glm::orthoRH_ZO(min.x, max.x, min.y, max.y, -max.z, -min.z);

  // Accepting points in a RH system, with +Y being up, projMatrix outputs them in a LH coordinate system, with +Y still up.
  // We need to go back to RH system and make +Y down, so that Vulkan's rasterizer doesn't rotate our picture incorrectly.
  // We can achieve both simultaneously by flipping the Y coordinate:
  for (int col = 0; col < 4; ++col) {
    projMatrix[col][1] *= -1.0f;
  }

  #ifndef NDEBUG
  for (int i = 0; i < 8; ++i) {
    glm::vec4 transformedCorner(projMatrix * viewMatrix * camera_subfrustum_corners[i]);
    transformedCorner /= transformedCorner.w;
    assert(transformedCorner.x >= -1.01f && transformedCorner.y >= -1.01f && transformedCorner.z >= -0.01f);
    assert(transformedCorner.x <= 1.01f && transformedCorner.y <= 1.01f && transformedCorner.z <= 1.01f);
  }
  #endif

  // #define GENERATE_GEOGEBRA_FRUSTUM_VIZ_COMMAND
  #ifdef GENERATE_GEOGEBRA_FRUSTUM_VIZ_COMMAND
  std::string command = "Execute({";
  for (int x = 0; x < 2; ++x) {
    for (int y = 0; y < 2; ++y) {
      for (int z = 0; z < 2; ++z) {
        glm::vec4 point = glm::inverse(projMatrix * viewMatrix) * glm::vec4(x * 2 - 1, y * 2 - 1, z, 1.0f);
        point /= point.w;
        command += std::format("\"L{0}=({1}, {2}, {3})\",", x * 4 + y * 2 + z, point[0], point[1], point[2]);
      }
    }
  }
  command += "})";
  spdlog::info(command);
  #endif

  return projMatrix * viewMatrix;
}

std::vector<etna::Image> ShadowMapRenderer::createCascades(uint32_t lights_count) {
  std::vector<etna::Image> result;
  result.reserve(lights_count * IMAGES_IN_CASCADE);
  for (uint32_t l = 0; l < lights_count; ++l) {
    for (uint32_t i = 0; i < IMAGES_IN_CASCADE; ++i) {
      result.push_back(etna::get_context().createImage(etna::Image::CreateInfo{
        .extent = vk::Extent3D{SHADOWMAP_RESOLUTION.x, SHADOWMAP_RESOLUTION.y, 1},
        .name = std::format("Image number {} of a shadowmap cascade", i),
        .format = ShadowMapRenderer::DEPTH_FORMAT,
        .imageUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eDepthStencilAttachment
      }));
    }
  }
  return result;
}

std::vector<BufferWithSize> ShadowMapRenderer::createIndirectCommands(uint32_t lights_count, std::span<const vk::DrawIndexedIndirectCommand> single_shadowmap_commands) {
  std::vector<BufferWithSize> result;
  result.reserve(lights_count * IMAGES_IN_CASCADE);

  for (uint32_t l = 0; l < lights_count; ++l) {
    for (uint32_t i = 0; i < IMAGES_IN_CASCADE; ++i) {
      size_t size = single_shadowmap_commands.size() * sizeof(vk::DrawIndexedIndirectCommand);
      result.emplace_back(
        etna::get_context().createBuffer(etna::Buffer::CreateInfo{
          .size = size,
          .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndirectBuffer,
          .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
          .name = std::format("Indirect commands buffer for shadowmap {0} of cascade {1}", i, l)
        }),
        size
      );

      transferHelper.uploadBuffer(*oneShotCommands, result.back().buffer, 0, single_shadowmap_commands);
    }
  }
  return result;
}

std::vector<BufferWithSize> ShadowMapRenderer::createDrawParamsIndices(uint32_t lights_count, size_t instance_to_draw_params_map_count) {
  std::vector<BufferWithSize> result;
  result.reserve(lights_count * IMAGES_IN_CASCADE);

  for (uint32_t l = 0; l < lights_count; ++l) {
    for (uint32_t i = 0; i < IMAGES_IN_CASCADE; ++i) {
      size_t size = instance_to_draw_params_map_count * sizeof(uint32_t);
      result.emplace_back(
        etna::get_context().createBuffer(etna::Buffer::CreateInfo{
          .size = size,
          .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
          .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
          .name = std::format("Indirect commands indices buffer for shadowmap {0} of cascade {1}", i, l)
        }),
        size
      );
    }
  }
  return result;
}

void ShadowMapRenderer::run(
  vk::CommandBuffer cmd_buf,

  const std::uint32_t light_view_proj_matrix_index,
  const etna::Buffer& lights_view_proj_mats,

  const etna::Image& shadowmaps_target,

  vk::Buffer vertex_buffer,
  vk::Buffer index_buffer,
  const etna::Buffer& transform_matrices,
  const etna::Buffer& transform_matrices_indices,
  vk::Buffer scene_indirect_draw_commands,
  uint32_t relem_count
)
{
  etna::set_state(cmd_buf, lights_view_proj_mats.get(), vk::PipelineStageFlagBits2::eAllGraphics, vk::AccessFlagBits2::eShaderRead);

  etna::set_state(
    cmd_buf,
    shadowmaps_target.get(),
    vk::PipelineStageFlagBits2::eFragmentShader,
    vk::AccessFlagBits2::eShaderWrite,
    vk::ImageLayout::eDepthAttachmentOptimal,
    vk::ImageAspectFlagBits::eDepth
  );

  etna::flush_barriers(cmd_buf);

    etna::RenderTargetState renderTargets(
      cmd_buf,
      {{0, 0}, {SHADOWMAP_RESOLUTION.x, SHADOWMAP_RESOLUTION.y}},
      {},
      {.image = shadowmaps_target.get(), .view = shadowmaps_target.getView(etna::Image::ViewParams{})});

    cmd_buf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());

    cmd_buf.bindVertexBuffers(0, {vertex_buffer}, {0});
    cmd_buf.bindIndexBuffer(index_buffer, 0, vk::IndexType::eUint32);

    {
      etna::ShaderProgramInfo programInfo = etna::get_shader_program(PROGRAM_NAME);

      etna::DescriptorSet set = etna::create_descriptor_set(
        programInfo.getDescriptorLayoutId(0),
        cmd_buf,
        {
          etna::Binding{0, transform_matrices.genBinding()},
          etna::Binding{1, lights_view_proj_mats.genBinding()},
          etna::Binding{2, transform_matrices_indices.genBinding()}
        }
      );

      cmd_buf.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics, pipeline.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
    }

    PushConstants pushConst{
      .projViewIndexInBuffer = light_view_proj_matrix_index
    };
    cmd_buf.pushConstants<PushConstants>(
      pipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, {pushConst});

    cmd_buf.drawIndexedIndirect(scene_indirect_draw_commands, vk::DeviceSize{0}, relem_count, sizeof(vk::DrawIndexedIndirectCommand));
}
