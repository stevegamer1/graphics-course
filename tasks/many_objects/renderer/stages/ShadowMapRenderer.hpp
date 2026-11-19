#pragma once
#include "BufferWithSize.hpp"
#include "etna/BlockingTransferHelper.hpp"
#include "etna/OneShotCmdMgr.hpp"
#include "GBufferLightResolver.hpp"
#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_enums.hpp>
#include <vulkan/vulkan_handles.hpp>
#include <vulkan/vulkan_structs.hpp>


class ShadowMapRenderer
{
public:
  ShadowMapRenderer();

  ShadowMapRenderer(const ShadowMapRenderer&) = delete;
  ShadowMapRenderer(ShadowMapRenderer&&) = delete;
  ShadowMapRenderer& operator=(const ShadowMapRenderer&) = delete;
  ShadowMapRenderer& operator=(ShadowMapRenderer&&) = delete;

  void loadShader();

  void createPipeline();

  static constexpr glm::uvec2 RESOLUTION{1024, 1024};  // approximately full hd screen
  static constexpr uint32_t IMAGES_IN_CASCADE = 3;
  static constexpr vk::Format DEPTH_FORMAT = vk::Format::eD32Sfloat;

  static glm::mat4x4 createViewProjMatrix(
    const GBufferLightResolver::Light& light,
    const std::array<glm::vec4, 8>& camera_subfrustum_corners
  );

  std::vector<etna::Image> createCascades(uint32_t lights_count);
  std::vector<BufferWithSize> createIndirectCommands(uint32_t lights_count, std::span<const vk::DrawIndexedIndirectCommand> single_shadowmap_commands);
  std::vector<BufferWithSize> createDrawParamsIndices(uint32_t lights_count, size_t instance_to_draw_params_map_count);
  
  void run(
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
  );

private:
  // TODO: replace zMult with "pancaking" technique.
  static constexpr float Z_MULT = 3.0f;  // Extension of light's frustum for invisible geometry to cast shadows.

  static float distanceToDepth(float dist, float cam_near, float cam_far);

public:
  struct DepthThresholdsPair {
    float minShadowMapDepth;
    float maxShadowMapDepth;
  };

  static DepthThresholdsPair getDepthThresholds(size_t image_index, float cam_near, float cam_far);

private:
  struct PushConstants
  {
    std::uint32_t projViewIndexInBuffer;
  };

  etna::GraphicsPipeline pipeline;
  const char* PROGRAM_NAME = "shadow_map_program";

  std::unique_ptr<etna::OneShotCmdMgr> oneShotCommands;
  etna::BlockingTransferHelper transferHelper;
};
