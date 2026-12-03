#pragma once

#include "Mandrill.h"

#include "SpecConst.h"

// The MLP path and precision are chosen at compile time. Keep these in sync with the defines of the same names in
// MLP.glsl: comment out USE_COOP_VECTOR in both for the FP32 path, or pick the same COOP_VECTOR_TYPE in both.
#define USE_COOP_VECTOR
#define COOP_VECTOR_TYPE VK_COMPONENT_TYPE_FLOAT16_KHR
// #define COOP_VECTOR_TYPE VK_COMPONENT_TYPE_FLOAT_E4M3_NV
// #define COOP_VECTOR_TYPE VK_COMPONENT_TYPE_FLOAT_E5M2_NV

using namespace Mandrill;

/// Buffer addresses of the network, as the Locations0 block in BillboardCloud.frag and BillboardTree.frag
struct BufferAddressMLP {
#ifdef USE_COOP_VECTOR
    VkDeviceAddress params;
    VkDeviceAddress weightOffsets;
    VkDeviceAddress biasOffsets;
    VkDeviceAddress hashTable;
    VkDeviceAddress hashLevelOffsets;
#else
    VkDeviceAddress weights;
    VkDeviceAddress biases;
#endif
};

/// <summary>
/// MLP with a learned input encoding (frequency encoding, hash grid or latent texture), read from an .mlp file
/// written by scripts/model.py and evaluated in MLP.glsl, with cooperative vectors or in FP32.
///
/// The network shape is passed to the shader as specialization constants, which are filled in as the file is read,
/// so the pipeline has to be recreated after loading.
/// </summary>
class EncodedMLP
{
public:
    MANDRILL_NON_COPYABLE(EncodedMLP)

    EncodedMLP(ptr<Device> pDevice, std::filesystem::path mlpPath, std::vector<SpecConst>& specializationConstants);

    /// <summary>
    /// Whether the file was read successfully. An invalid network must not be attached or bound.
    /// </summary>
    bool isValid() const
    {
        return mValid;
    }

    /// <summary>
    /// Attach the network to the shader that runs the inference.
    /// </summary>
    /// <param name="pShader">Shader to attach to</param>
    /// <param name="name">Name the shader gives the block holding the buffer addresses</param>
    void attachTo(ptr<Shader> pShader, const std::string& name = "locMlp");

    /// <summary>
    /// Bind the set the network lives in. Call after attachTo().
    /// </summary>
    /// <param name="cmd">Command buffer to use</param>
    /// <param name="bindPoint">Bind point in pipeline</param>
    void bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint);

    std::filesystem::path getPath() const
    {
        return mPath;
    }

private:
    /// <summary>
    /// The latent texture (phi plane) of an encoding 4 or 5 model, as stored in the file: resolution x resolution
    /// texels for each of phiDim slices, featureDim features per texel, ordered (slice, y, x, feature).
    /// </summary>
    struct PhiPlane {
        uint32_t resolution = 0;
        uint32_t phiDim = 0;
        uint32_t featureDim = 0;
        std::vector<float> data;
    };

    /// <summary>
    /// Read the latent texture that follows an encoding 4 or 5 header.
    /// </summary>
    static PhiPlane readPhiPlane(std::ifstream& is);

    /// <summary>
    /// Create the 3D textures the shader samples the latent texture from, four features each. The shader declares
    /// them for every model, so a model without a latent texture gets small placeholder textures.
    /// </summary>
    void createPhiPlaneTextures(const PhiPlane& plane);

#ifdef USE_COOP_VECTOR
    bool loadFromFileCoopVec(std::filesystem::path mlpPath, std::vector<SpecConst>& specializationConstants);
#endif
    bool loadFromFile(std::filesystem::path mlpPath, std::vector<SpecConst>& specializationConstants);

    ptr<Device> mpDevice;

    std::filesystem::path mPath;
    bool mValid = false;

    size_t coopVecQuerySize(uint32_t rows, uint32_t columns);
    size_t coopVecConvert(void* dstData, size_t dstSize, void* srcData, size_t srcSize, uint32_t rows,
                          uint32_t columns);
    bool setupCooperativeVector();

    // Cooperative vector params
    PFN_vkConvertCooperativeVectorMatrixNV mpfnVkConvertCooperativeVectorMatrixNV = nullptr;
    ptr<Buffer> mpParams;
    ptr<Buffer> mpWeightOffsets;
    ptr<Buffer> mpBiasOffsets;
    ptr<Buffer> mpHashTable;
    ptr<Buffer> mpHashLevelOffsets;
    std::vector<ptr<Texture>> mPhiPlaneTextures;

    // FP32 params
    ptr<Buffer> mpWeights;
    ptr<Buffer> mpBiases;

    // Param buffer locations, and the shader they are attached to
    ptr<Buffer> mpLocations;
    ptr<Shader> mpShader;
    std::string mResourceName;
};
