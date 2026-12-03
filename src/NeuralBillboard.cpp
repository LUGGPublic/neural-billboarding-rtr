#include "NeuralBillboard.h"

#include "SpecConst.h"

static VkSpecializationInfo initializeSpecializationConstants(std::vector<SpecConst>& specializationConstants,
                                                              std::vector<VkSpecializationMapEntry>& mapEntries)
{
    // Keep in sync with the constant_id defaults in MLP.glsl
    specializationConstants.emplace_back(SpecConst(8u));
    specializationConstants.emplace_back(SpecConst(4u));
    specializationConstants.emplace_back(SpecConst(4u));
    specializationConstants.emplace_back(SpecConst(32u));
    specializationConstants.emplace_back(SpecConst(0u));
    specializationConstants.emplace_back(SpecConst(10u));
    specializationConstants.emplace_back(SpecConst(16u));
    specializationConstants.emplace_back(SpecConst(2u));
    specializationConstants.emplace_back(SpecConst(16u));
    specializationConstants.emplace_back(SpecConst(1.5f));
    specializationConstants.emplace_back(SpecConst(512u));
    specializationConstants.emplace_back(SpecConst(8u));
    specializationConstants.emplace_back(SpecConst(8u));

    mapEntries.resize(specializationConstants.size());
    for (uint32_t i = 0; i < mapEntries.size(); i++) {
        mapEntries[i] = {
            .constantID = i,
            .offset = i * static_cast<uint32_t>(sizeof(SpecConst)),
            .size = sizeof(SpecConst),
        };
    }
    VkSpecializationInfo info = {
        .mapEntryCount = count(mapEntries),
        .pMapEntries = mapEntries.data(),
        .dataSize = specializationConstants.size() * sizeof(SpecConst),
        .pData = specializationConstants.data(),
    };
    return info;
}

NeuralBillboard::NeuralBillboard(ptr<Device> pDevice, ptr<Pass> pPass, const std::filesystem::path& vertexShader,
                                 const std::filesystem::path& fragmentShader)
    : mpDevice(pDevice), mpPass(pPass)
{
    // Default values for specialization constants
    mSpecializationInfo = initializeSpecializationConstants(mSpecializationConstants, mSpecializationMapEntries);

    // Create shader
    std::vector<ShaderDesc> shaderDesc;
    shaderDesc.emplace_back(vertexShader.c_str(), "main", VK_SHADER_STAGE_VERTEX_BIT);
    shaderDesc.emplace_back(fragmentShader.c_str(), "main", VK_SHADER_STAGE_FRAGMENT_BIT, &mSpecializationInfo);
    mpShader = mpDevice->createShader(shaderDesc);
}

void NeuralBillboard::bindMLP(VkCommandBuffer cmd)
{
    mpMLP->bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
}
