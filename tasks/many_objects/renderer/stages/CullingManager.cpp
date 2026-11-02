#include "CullingManager.hpp"
#include <cmath>
#include <glm/ext/scalar_constants.hpp>
#include <glm/fwd.hpp>
#include <vulkan/vulkan_enums.hpp>
#include "etna/Etna.hpp"
#include "etna/GlobalContext.hpp"
#include "etna/PipelineManager.hpp"


void CullingManager::loadShader() {
    etna::create_program(
        PROGRAM_NAME, 
        {MANY_OBJECTS_RENDERER_SHADERS_ROOT "cull.comp.spv"}
    );
}

void CullingManager::createPipeline() {
    auto& pipelineManager = etna::get_context().getPipelineManager();
    pipeline = pipelineManager.createComputePipeline(PROGRAM_NAME, {});
}

CullingManager::Frustum CullingManager::getFrustum(float vfov, float near, float far, float aspect) {
    vfov = vfov / 180.0f * glm::pi<float>();

    Frustum result;
    float fov = 2.0f * atan(tan(vfov / 2.0f) * aspect);  // horizontal fov

    result.near = glm::vec4(0, 0, -1, near);
    result.far = glm::vec4(0, 0, 1, -far);
    result.left = glm::vec4(cos(fov / 2.0f), 0, -sin(fov / 2.0f), 0);
    result.right = glm::vec4(-cos(fov / 2.0f), 0, -sin(fov / 2.0f), 0);
    result.top = glm::vec4(0, -cos(vfov / 2.0f), -sin(vfov / 2.0f), 0);
    result.bottom = glm::vec4(0, cos(vfov / 2.0f), -sin(vfov / 2.0f), 0);

    return result;
}

void CullingManager::run(
    vk::CommandBuffer cmd_buf,

    const etna::Buffer& draw_params,
    const etna::Buffer& aabbs,
    const etna::Buffer& indirect_commands,
    const etna::Buffer& draw_params_indices,
    const etna::Buffer& command_indices,
    
    uint32_t instance_count,
    const Frustum& camera_frustum) {    
    etna::set_state(cmd_buf, draw_params.get(), 
        vk::PipelineStageFlagBits2::eComputeShader, 
        vk::AccessFlagBits2::eShaderRead);

    etna::set_state(cmd_buf, aabbs.get(),
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);

    etna::set_state(cmd_buf, indirect_commands.get(),
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);

    etna::set_state(cmd_buf, draw_params_indices.get(),
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderWrite);

    etna::set_state(cmd_buf, command_indices.get(),
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);

    cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.getVkPipeline());

    auto programInfo = etna::get_shader_program(PROGRAM_NAME);

    auto set = etna::create_descriptor_set(
        programInfo.getDescriptorLayoutId(0),
        cmd_buf,
        {
            etna::Binding{0, draw_params.genBinding()},
            etna::Binding{1, aabbs.genBinding()},
            etna::Binding{2, indirect_commands.genBinding()},
            etna::Binding{3, draw_params_indices.genBinding()},
            etna::Binding{4, command_indices.genBinding()},
        }
    );

    cmd_buf.bindDescriptorSets(
        vk::PipelineBindPoint::eCompute,
        pipeline.getVkPipelineLayout(),
        0,
        {set.getVkSet()},
        {}
    );

    PushConstants pushConsts{
        .camera_frustum = camera_frustum,
        .instances_to_cull_count = instance_count
    };
    cmd_buf.pushConstants<PushConstants>(
        pipeline.getVkPipelineLayout(),
        vk::ShaderStageFlagBits::eCompute,
        0,
        {pushConsts}
    );

    etna::flush_barriers(cmd_buf);

    size_t groupSizeX = 16;
    uint32_t groupCountX = uint32_t((instance_count + groupSizeX - 1) / groupSizeX);  // Division with rounding up.
    cmd_buf.dispatch(groupCountX, 1, 1);
}
