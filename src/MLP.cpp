#include "MLP.h"

#include "glm/detail/type_half.hpp"

EncodedMLP::EncodedMLP(ptr<Device> pDevice, std::filesystem::path mlpPath,
                       std::vector<SpecConst>& specializationConstants)
    : mpDevice(pDevice), mPath(mlpPath)
{
#ifdef USE_COOP_VECTOR
    mValid = setupCooperativeVector() && loadFromFileCoopVec(mlpPath, specializationConstants);
#else
    mValid = loadFromFile(mlpPath, specializationConstants);
#endif
}

EncodedMLP::PhiPlane EncodedMLP::readPhiPlane(std::ifstream& is)
{
    PhiPlane plane;
    is.read(reinterpret_cast<char*>(&plane.resolution), sizeof(uint32_t));
    is.read(reinterpret_cast<char*>(&plane.phiDim), sizeof(uint32_t));
    is.read(reinterpret_cast<char*>(&plane.featureDim), sizeof(uint32_t));
    const size_t size = static_cast<size_t>(plane.resolution) * plane.resolution * plane.phiDim * plane.featureDim;
    plane.data.resize(size);
    is.read(reinterpret_cast<char*>(plane.data.data()), size * sizeof(float));
    return plane;
}

void EncodedMLP::createPhiPlaneTextures(const PhiPlane& plane)
{
    mPhiPlaneTextures.clear();

    if (plane.data.empty()) {
        // Placeholder plane
        const uint8_t data[] = {
            0xff, 0x00, 0xff, 0xff, 0x88, 0x00, 0xff, 0xff, 0xff, 0x00, 0xff, 0xff, 0x88, 0x00, 0xff, 0xff,
            0x88, 0x00, 0xff, 0xff, 0xff, 0x00, 0xff, 0xff, 0xff, 0x00, 0xff, 0xff, 0x88, 0x00, 0xff, 0xff,
        };
        const uint32_t width = 2;
        const uint32_t height = 2;
        const uint32_t depth = 2;
        const uint32_t bytesPerPixel = 4;
        mPhiPlaneTextures.push_back(mpDevice->createTextureFromBuffer(TextureType::Texture3D, VK_FORMAT_R8G8B8A8_UNORM,
                                                                      data, width, height, depth, bytesPerPixel));
        mPhiPlaneTextures.push_back(mpDevice->createTextureFromBuffer(TextureType::Texture3D, VK_FORMAT_R8G8B8A8_UNORM,
                                                                      data, width, height, depth, bytesPerPixel));
        return;
    }

    const uint32_t W = plane.resolution;
    const uint32_t H = plane.resolution;
    const uint32_t D = plane.phiDim;
    const uint32_t C = plane.featureDim;

    for (uint32_t dim = 0; dim < C; dim += 4) {
        std::vector<float> volumeData(static_cast<size_t>(W) * H * D * 4, 0.0f);

        for (uint32_t p = 0; p < D; p++) {
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    for (uint32_t c = 0; c < 4; c++) {
                        const uint32_t featureIndex = dim + c;
                        const size_t dstIndex = (((static_cast<size_t>(p) * H + y) * W + x) * 4 + c);
                        if (featureIndex < C) {
                            const size_t srcIndex = ((static_cast<size_t>(p) * H + y) * W + x) * C + featureIndex;
                            volumeData[dstIndex] = plane.data[srcIndex];
                        }
                    }
                }
            }
        }

        const uint32_t bytesPerPixel = 4 * sizeof(float);
        const bool mipmap = false;
        mPhiPlaneTextures.push_back(mpDevice->createTextureFromBuffer(
            TextureType::Texture3D, VK_FORMAT_R32G32B32A32_SFLOAT, volumeData.data(), W, H, D, bytesPerPixel, mipmap));

        mPhiPlaneTextures.back()->setAddressMode(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                                 VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                                 VK_SAMPLER_ADDRESS_MODE_REPEAT); // Phi is periodic
    }
}

#ifdef USE_COOP_VECTOR
bool EncodedMLP::loadFromFileCoopVec(std::filesystem::path mlpPath, std::vector<SpecConst>& specializationConstants)
{
    const size_t matrixAlignment = 64;
    const size_t vectorAlignment = 16;

    std::ifstream is(mlpPath, std::ios::binary);
    if (!is.is_open()) {
        Log::Error("Unable to open {}", mlpPath.string());
        return false;
    }

    // Read MLP parameters from file
    uint32_t encoding = 0;

    uint32_t freqDim = 0;

    uint32_t hashLevels = 0;
    uint32_t hashTotalEntries = 0;
    uint32_t hashFeaturesPerLevel = 0;
    uint32_t hashBaseResolution = 0;
    uint32_t hashLog2HashMapSize = 0;
    float hashPerLevelScale = 0;
    std::vector<float> hashTable;
    std::vector<uint32_t> hashLevelOffsets;

    PhiPlane phiPlane;

    uint32_t layerCount = 0;

    is.read(reinterpret_cast<char*>(&encoding), sizeof(uint32_t));
    if (encoding == 1) {
        is.read(reinterpret_cast<char*>(&freqDim), sizeof(uint32_t));
    } else if (encoding == 2) {
        is.read(reinterpret_cast<char*>(&hashLevels), sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(&hashFeaturesPerLevel), sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(&hashLog2HashMapSize), sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(&hashBaseResolution), sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(&hashPerLevelScale), sizeof(float));
        uint32_t hashTableSize;
        is.read(reinterpret_cast<char*>(&hashTableSize), sizeof(uint32_t));
        hashTable.resize(hashTableSize);
        for (uint32_t i = 0; i < hashTableSize; i++) {
            float value = 0.0f;
            is.read(reinterpret_cast<char*>(&value), sizeof(float));
            hashTable[i] = value;
        }
        uint32_t offset = 0;
        for (uint32_t i = 0; i < hashLevels; i++) {
            float scale = std::exp2f(i * std::log2(hashPerLevelScale)) * hashBaseResolution - 1.0f;
            uint32_t res = static_cast<uint32_t>(std::ceil(scale) + 1);
            uint32_t params =
                std::min(static_cast<uint32_t>(std::pow(res, 2.0)), static_cast<uint32_t>(1 << hashLog2HashMapSize));
            params = static_cast<uint32_t>(Helpers::alignTo(params, 8));
            hashLevelOffsets.push_back(offset);
            offset += params;
        }
        hashLevelOffsets.push_back(static_cast<uint32_t>(hashTable.size()) / hashFeaturesPerLevel);
    } else if (encoding == 4 || encoding == 5) {
        phiPlane = readPhiPlane(is);
    } else if (encoding != 0) {
        Log::Error("{}: unknown encoding {}", mlpPath.string(), encoding);
        return false;
    }

    is.read(reinterpret_cast<char*>(&layerCount), sizeof(uint32_t));
    if (!is || layerCount < 2) {
        Log::Error("{}: not a valid MLP file", mlpPath.string());
        return false;
    }

    std::vector<uint32_t> inputs(layerCount);
    std::vector<uint32_t> outputs(layerCount);
    std::vector<std::vector<float>> weights(layerCount);
    std::vector<std::vector<float>> biases(layerCount);
    std::vector<size_t> weightSizes(layerCount);
    std::vector<uint32_t> weightOffsets(layerCount);
    std::vector<size_t> biasSizes(layerCount);
    std::vector<uint32_t> biasOffsets(layerCount);
    size_t offset = 0;

    for (uint32_t i = 0; i < layerCount; i++) {
        is.read(reinterpret_cast<char*>(&outputs[i]), sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(&inputs[i]), sizeof(uint32_t));

        uint32_t weightCount = inputs[i] * outputs[i];
        for (uint32_t w = 0; w < weightCount; w++) {
            float weight = 0.0f;
            is.read(reinterpret_cast<char*>(&weight), sizeof(float));
            weights[i].push_back(weight);
        }

        uint32_t biasCount;
        is.read(reinterpret_cast<char*>(&biasCount), sizeof(uint32_t));
        for (uint32_t b = 0; b < biasCount; b++) {
            float bias = 0.0f;
            is.read(reinterpret_cast<char*>(&bias), sizeof(float));
            biases[i].push_back(bias);
        }

        weightSizes[i] = coopVecQuerySize(outputs[i], inputs[i]);
        biasSizes[i] = outputs[i] * sizeof(uint16_t); // Biases are stored as FP16

        offset = Helpers::alignTo(offset, matrixAlignment);
        weightOffsets[i] = static_cast<uint32_t>(offset);
        offset += weightSizes[i];

        offset = Helpers::alignTo(offset, vectorAlignment);
        biasOffsets[i] = static_cast<uint32_t>(offset);
        offset += biasSizes[i];
    }

    if (!is) {
        Log::Error("{}: the file ends before the last layer", mlpPath.string());
        return false;
    }
    is.close();

    std::vector<uint8_t> params(offset, 0);

    for (uint32_t i = 0; i < layerCount; i++) {
        coopVecConvert(params.data() + weightOffsets[i], weightSizes[i], weights[i].data(),
                       weights[i].size() * sizeof(float), outputs[i], inputs[i]);
        std::vector<uint16_t> bias16(biases[i].size());
        std::transform(biases[i].begin(), biases[i].end(), bias16.begin(),
                       [](float v) { return glm::detail::toFloat16(v); });
        std::memcpy(params.data() + biasOffsets[i], bias16.data(), biasSizes[i]);
    }

    // Setup and transfer parameters
    mpParams = mpDevice->createBuffer(params.size(),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mpParams->copyFromHost(params.data(), params.size());

    mpWeightOffsets = mpDevice->createBuffer(weightOffsets.size() * sizeof(uint32_t),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mpWeightOffsets->copyFromHost(weightOffsets.data(), weightOffsets.size() * sizeof(uint32_t));

    mpBiasOffsets = mpDevice->createBuffer(biasOffsets.size() * sizeof(uint32_t),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mpBiasOffsets->copyFromHost(biasOffsets.data(), biasOffsets.size() * sizeof(uint32_t));

    if (encoding == 2) {
        mpHashTable = mpDevice->createBuffer(hashTable.size() * sizeof(float),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mpHashTable->copyFromHost(hashTable.data(), hashTable.size() * sizeof(float));
        mpHashLevelOffsets =
            mpDevice->createBuffer(hashLevelOffsets.size() * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mpHashLevelOffsets->copyFromHost(hashLevelOffsets.data(), hashLevelOffsets.size() * sizeof(uint32_t));
    }
    createPhiPlaneTextures(phiPlane);

    // Setup and transfer location buffer
    mpLocations = mpDevice->createBuffer(sizeof(BufferAddressMLP),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    BufferAddressMLP loc = {
        .params = mpParams->getDeviceAddress(),
        .weightOffsets = mpWeightOffsets->getDeviceAddress(),
        .biasOffsets = mpBiasOffsets->getDeviceAddress(),
    };

    if (encoding == 2) {
        loc.hashTable = mpHashTable->getDeviceAddress();
        loc.hashLevelOffsets = mpHashLevelOffsets->getDeviceAddress();
    }

    mpLocations->copyFromHost(&loc, sizeof(BufferAddressMLP));

    // Set specialization constants for the MLP shader code (the pipeline has to be recreated)
    specializationConstants[0].uintValue = inputs[0];               // Input of MLP
    specializationConstants[1].uintValue = outputs[layerCount - 1]; // Output of MLP
    specializationConstants[2].uintValue = layerCount;              // Number of layers in MLP
    specializationConstants[3].uintValue = inputs[1];               // Number of neurons in a hidden layer
    specializationConstants[4].uintValue = encoding;                // Encoding to use
    specializationConstants[5].uintValue = freqDim;                 // Dimensions for frequency encoding
    specializationConstants[6].uintValue = hashLevels;              // Number of hash levels
    specializationConstants[7].uintValue = hashFeaturesPerLevel;    // Number of features per hash level
    specializationConstants[8].uintValue = hashBaseResolution;      // Resolution of the base level
    specializationConstants[9].floatValue = hashPerLevelScale;      // Scale factor for each level
    specializationConstants[10].uintValue = phiPlane.resolution;    // Resolution of phi plane
    specializationConstants[11].uintValue = phiPlane.phiDim;        // Phi dimensions of phi plane
    specializationConstants[12].uintValue = phiPlane.featureDim;    // Feature dimensions of phi plane
    return true;
}
#endif

bool EncodedMLP::loadFromFile(std::filesystem::path mlpPath, std::vector<SpecConst>& specializationConstants)
{
    std::ifstream is(mlpPath, std::ios::binary);
    if (!is.is_open()) {
        Log::Error("Unable to open {}", mlpPath.string());
        return false;
    }

    // Read MLP parameters from file
    uint32_t encoding = 0;
    uint32_t freqDim = 0;
    PhiPlane phiPlane;
    uint32_t layerCount = 0;
    is.read(reinterpret_cast<char*>(&encoding), sizeof(uint32_t));
    if (encoding == 1) {
        is.read(reinterpret_cast<char*>(&freqDim), sizeof(uint32_t));
    } else if (encoding == 4 || encoding == 5) {
        phiPlane = readPhiPlane(is);
    } else if (encoding == 2) {
        Log::Error("{}: the hash grid encoding is only supported with cooperative vectors", mlpPath.string());
        return false;
    } else if (encoding != 0) {
        Log::Error("{}: unknown encoding {}", mlpPath.string(), encoding);
        return false;
    }
    is.read(reinterpret_cast<char*>(&layerCount), sizeof(uint32_t));
    if (!is || layerCount < 2) {
        Log::Error("{}: not a valid MLP file", mlpPath.string());
        return false;
    }

    std::vector<uint32_t> inputs = std::vector<uint32_t>(layerCount);
    std::vector<uint32_t> outputs = std::vector<uint32_t>(layerCount);
    std::vector<float> weights;
    std::vector<float> biases;

    for (uint32_t i = 0; i < layerCount; i++) {
        is.read(reinterpret_cast<char*>(&outputs[i]), sizeof(uint32_t));
        is.read(reinterpret_cast<char*>(&inputs[i]), sizeof(uint32_t));

        uint32_t weightCount = inputs[i] * outputs[i];
        for (uint32_t w = 0; w < weightCount; w++) {
            float weight = 0.0f;
            is.read(reinterpret_cast<char*>(&weight), sizeof(float));
            weights.push_back(weight);
        }

        uint32_t biasCount;
        is.read(reinterpret_cast<char*>(&biasCount), sizeof(uint32_t));
        for (uint32_t b = 0; b < biasCount; b++) {
            float bias = 0.0f;
            is.read(reinterpret_cast<char*>(&bias), sizeof(float));
            biases.push_back(bias);
        }
    }

    if (!is) {
        Log::Error("{}: the file ends before the last layer", mlpPath.string());
        return false;
    }
    is.close();

    // Create buffers
    mpWeights = mpDevice->createBuffer(weights.size() * sizeof(float),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    mpBiases = mpDevice->createBuffer(biases.size() * sizeof(float),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // Transfer data
    mpWeights->copyFromHost(weights.data(), weights.size() * sizeof(float));
    mpBiases->copyFromHost(biases.data(), biases.size() * sizeof(float));

    createPhiPlaneTextures(phiPlane);

    // Setup and transfer location buffer
    mpLocations = mpDevice->createBuffer(sizeof(BufferAddressMLP),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    BufferAddressMLP loc = {
#ifndef USE_COOP_VECTOR
        .weights = mpWeights->getDeviceAddress(),
        .biases = mpBiases->getDeviceAddress(),
#endif
    };

    mpLocations->copyFromHost(&loc, sizeof(BufferAddressMLP));

    // Set specialization constants for the MLP shader code (the pipeline has to be recreated)
    specializationConstants[0] = inputs[0];                      // Input of MLP
    specializationConstants[1] = outputs[layerCount - 1];        // Output of MLP
    specializationConstants[2] = layerCount;                     // Number of layers in MLP
    specializationConstants[3] = inputs[1];                      // Number of neurons in a hidden layer
    specializationConstants[4] = encoding;                       // Encoding to use
    specializationConstants[5] = freqDim;                        // Dimensions for frequency encoding
    specializationConstants[10].uintValue = phiPlane.resolution; // Resolution of phi plane
    specializationConstants[11].uintValue = phiPlane.phiDim;     // Phi dimensions of phi plane
    specializationConstants[12].uintValue = phiPlane.featureDim; // Feature dimensions of phi plane
    return true;
}

size_t EncodedMLP::coopVecQuerySize(uint32_t rows, uint32_t columns)
{
    size_t dstSize = 0;

    VkConvertCooperativeVectorMatrixInfoNV info = {
        .sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV,
        .srcSize = sizeof(float) * rows * columns,
        .pDstSize = &dstSize,
        .srcComponentType = VK_COMPONENT_TYPE_FLOAT32_KHR,
        .dstComponentType = COOP_VECTOR_TYPE,
        .numRows = rows,
        .numColumns = columns,
        .srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV,
        .srcStride = sizeof(float) * columns,
        .dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV,
    };
    mpfnVkConvertCooperativeVectorMatrixNV(mpDevice->getDevice(), &info);

    return dstSize;
}

size_t EncodedMLP::coopVecConvert(void* dstData, size_t dstSize, void* srcData, size_t srcSize, uint32_t rows,
                                  uint32_t columns)
{
    VkConvertCooperativeVectorMatrixInfoNV info = {
        .sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV,
        .srcSize = sizeof(float) * rows * columns,
        .srcData = {.hostAddress = srcData},
        .pDstSize = &dstSize,
        .dstData = {.hostAddress = dstData},
        .srcComponentType = VK_COMPONENT_TYPE_FLOAT32_KHR,
        .dstComponentType = COOP_VECTOR_TYPE,
        .numRows = rows,
        .numColumns = columns,
        .srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV,
        .srcStride = sizeof(float) * columns,
        .dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV,
        .dstStride = 0,
    };

    mpfnVkConvertCooperativeVectorMatrixNV(mpDevice->getDevice(), &info);

    return dstSize;
}

bool EncodedMLP::setupCooperativeVector()
{
    mpfnVkConvertCooperativeVectorMatrixNV = (PFN_vkConvertCooperativeVectorMatrixNV)vkGetInstanceProcAddr(
        mpDevice->getInstance(), "vkConvertCooperativeVectorMatrixNV");
    if (!mpfnVkConvertCooperativeVectorMatrixNV) {
        Log::Error("Cooperative vectors (VK_NV_cooperative_vector) are not supported. Comment out USE_COOP_VECTOR in "
                   "MLP.h and MLP.glsl to build the FP32 path.");
        return false;
    }
    return true;
}

void EncodedMLP::attachTo(ptr<Shader> pShader, const std::string& name)
{
    if (!mValid) {
        Log::Error("EncodedMLP::attachTo() - {} was not loaded", mPath.string());
        return;
    }

    mpShader = pShader;
    mResourceName = name;

    pShader->setResource(name, mpLocations);

    if (pShader->hasResource("phiPlane")) {
        pShader->setResource("phiPlane", mPhiPlaneTextures);
    }
}

void EncodedMLP::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint)
{
    if (!mpShader) {
        Log::Error("EncodedMLP::bind() - The MLP has not been attached to a shader");
        return;
    }

    auto info = mpShader->getResourceInfo(mResourceName);
    if (info) {
        mpShader->bindResources(cmd, bindPoint, info->set);
    }
}
