#pragma once

#include "Mandrill.h"

#include "MLP.h"

using namespace Mandrill;

/// A camera-facing quad shaded by an EncodedMLP. CloudBillboard and TreeBillboard set up the pipeline and the MLP.
class NeuralBillboard
{
public:
    MANDRILL_NON_COPYABLE(NeuralBillboard)
    NeuralBillboard(ptr<Device> pDevice, ptr<Pass> pPass, const std::filesystem::path& vertexShader,
                    const std::filesystem::path& fragmentShader);
    virtual ~NeuralBillboard() = default;

    /// Whether the model was loaded. An invalid billboard must not be drawn.
    bool isValid() const
    {
        return mpMLP && mpMLP->isValid();
    }

    void bindMLP(VkCommandBuffer cmd);

    ptr<Pipeline> getPipeline() const
    {
        return mpPipeline;
    }

    ptr<Shader> getShader() const
    {
        return mpShader;
    }

    ptr<EncodedMLP> getMLP() const
    {
        return mpMLP;
    }

protected:
    ptr<Device> mpDevice;
    ptr<Pass> mpPass;
    ptr<Shader> mpShader;
    ptr<Pipeline> mpPipeline;

    ptr<EncodedMLP> mpMLP;

    std::vector<SpecConst> mSpecializationConstants;
    std::vector<VkSpecializationMapEntry> mSpecializationMapEntries;
    VkSpecializationInfo mSpecializationInfo;
};
