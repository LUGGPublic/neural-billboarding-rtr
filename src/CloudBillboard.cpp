#include "CloudBillboard.h"

#include "Vertex.h"

CloudBillboard::CloudBillboard(ptr<Device> pDevice, ptr<Pass> pPass, const std::filesystem::path& modelPath)
    : NeuralBillboard(pDevice, pPass, "NeuralBillboarding/BillboardCloud.vert",
                      "NeuralBillboarding/BillboardCloud.frag")
{
    std::vector<VkPipelineColorBlendAttachmentState> blendStates = {{
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    }};

    PipelineDesc desc(BillboardVertex::BindingDescriptions, BillboardVertex::AttributeDescriptions, blendStates);

    // Blended: depth tested against the opaque geometry, but not writing depth
    desc.depthWriteEnable = VK_FALSE;

    mpPipeline = mpDevice->createPipeline(mpPass, mpShader, desc);

    mpMLP = make_ptr<EncodedMLP>(mpDevice, modelPath, mSpecializationConstants);
    if (!mpMLP->isValid()) {
        return;
    }
    mpMLP->attachTo(mpShader);

    // Recreate the pipeline with the specialization constants of the loaded MLP
    mpPipeline->recreate();
}
