#include "SkyAtmosphere.h"

#include <cmath>

namespace
{
    constexpr VkFormat kLutFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
    constexpr float kPi = 3.14159265358979323846f;

    float luminance(glm::vec3 c)
    {
        return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
    }

    // The parameterizations below mirror the ones of the same names in Atmosphere.glsl

    float subUvToUnit(float u, float size)
    {
        return (u - 0.5f / size) * (size / (size - 1.0f));
    }

    float texelCentreToUnit(float coord, float count)
    {
        return (coord * count - 0.5f) / glm::max(count - 1.0f, 1.0f);
    }

    float unitToTexelCentre(float unit, float count)
    {
        return (unit * (count - 1.0f) + 0.5f) / glm::max(count, 1.0f);
    }

    float sunZenithToLutCoord(float cosSunZenith, float slices)
    {
        float sign = cosSunZenith < 0.0f ? -1.0f : 1.0f;
        float unit = 0.5f + 0.5f * sign * std::sqrt(std::abs(cosSunZenith));
        return unitToTexelCentre(glm::clamp(unit, 0.0f, 1.0f), slices);
    }

    float lutCoordToSunZenith(float coord, float slices)
    {
        float s = 2.0f * (texelCentreToUnit(coord, slices) - 0.5f);
        return glm::clamp((s < 0.0f ? -1.0f : 1.0f) * s * s, -1.0f, 1.0f);
    }

    /// View zenith cosine of a row of the sky view table, v in [0, 1]
    float skyViewZenith(float v, float height, float viewHeight, float bottomRadius)
    {
        v = subUvToUnit(v, height);
        float horizon = std::sqrt(glm::max(viewHeight * viewHeight - bottomRadius * bottomRadius, 0.0f));
        float beta = std::acos(glm::clamp(horizon / viewHeight, -1.0f, 1.0f));
        float zenithHorizonAngle = kPi - beta;
        if (v < 0.5f) {
            float coord = 1.0f - 2.0f * v;
            coord = 1.0f - coord * coord;
            return std::cos(zenithHorizonAngle * coord);
        }
        float coord = v * 2.0f - 1.0f;
        return std::cos(zenithHorizonAngle + beta * coord * coord);
    }

    /// Azimuth from the sun, in radians, of a column of the sky view table, u in [0, 1]
    float skyViewAzimuth(float u, float width)
    {
        u = subUvToUnit(u, width);
        float coord = u * u;
        return std::acos(glm::clamp(-(coord * 2.0f - 1.0f), -1.0f, 1.0f));
    }
} // namespace

SkyAtmosphere::SkyAtmosphere(ptr<Device> pDevice, ptr<Pass> pPass, ptr<Camera> pCamera)
    : mpDevice(pDevice), mpPass(pPass), mpCamera(pCamera)
{
    mpParamsBuffer = mpDevice->createBuffer(sizeof(Params), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    // The sky view table comes back to the host once per build, to average the sky for the billboards' ambient light
    VkDeviceSize skyViewBytes =
        static_cast<VkDeviceSize>(kSkyViewWidth) * kSkyViewHeight * kSkyViewSunSlices * 4 * sizeof(float);
    mpSkyViewStaging = mpDevice->createBuffer(skyViewBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    createPipelines();
    createLuts();

    auto pBackgroundShader = mpBackgroundPipeline->getShader();
    pBackgroundShader->setResource("camera", mpCamera->getUniformBuffer());
    pBackgroundShader->setResource("sky", mpParamsBuffer);
    pBackgroundShader->setResource("transmittanceLut", mpTransmittanceLut);
    pBackgroundShader->setResource("skyViewLut", mpSkyViewLut);
}

void SkyAtmosphere::createPipelines()
{
    auto createCompute = [&](const char* pShaderFile) {
        std::vector<ShaderDesc> shaderDesc;
        shaderDesc.emplace_back(pShaderFile, "main", VK_SHADER_STAGE_COMPUTE_BIT);
        auto pShader = mpDevice->createShader(shaderDesc);
        return mpDevice->createComputePipeline(pShader, ComputePipelineDesc());
    };

    mpTransmittancePipeline = createCompute("NeuralBillboarding/SkyTransmittance.comp");
    mpMultiScatterPipeline = createCompute("NeuralBillboarding/SkyMultiScatter.comp");
    mpSkyViewPipeline = createCompute("NeuralBillboarding/SkyView.comp");

    std::vector<VkVertexInputBindingDescription> emptyBindingDescription;
    std::vector<VkVertexInputAttributeDescription> emptyAttributeDescription;
    PipelineDesc pipelineDesc = PipelineDesc(emptyBindingDescription, emptyAttributeDescription);
    pipelineDesc.depthTestEnable = VK_FALSE;

    std::vector<ShaderDesc> shaderDesc;
    shaderDesc.emplace_back("NeuralBillboarding/Fullscreen.vert", "main", VK_SHADER_STAGE_VERTEX_BIT);
    shaderDesc.emplace_back("NeuralBillboarding/Sky.frag", "main", VK_SHADER_STAGE_FRAGMENT_BIT);
    auto pShader = mpDevice->createShader(shaderDesc);
    mpBackgroundPipeline = mpDevice->createPipeline(mpPass, pShader, pipelineDesc);
}

void SkyAtmosphere::createLuts()
{
    // Transfer source as well, because the sky-view table is read back to the CPU after a build
    auto createLut = [&](uint32_t width, uint32_t height, uint32_t depth = 1) {
        auto pImage = mpDevice->createImage(
            width, height, depth, 1, VK_SAMPLE_COUNT_1_BIT, kLutFormat, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        pImage->createImageView(VK_IMAGE_ASPECT_COLOR_BIT);

        // A build moves the table into GENERAL and back, so it starts in the layout every reader expects
        VkCommandBuffer cmd = Helpers::cmdBegin(mpDevice);
        Helpers::imageBarrier(cmd, pImage->getImage(), VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        Helpers::cmdEnd(mpDevice, cmd);

        auto pTexture = mpDevice->createTextureFromImage(pImage);
        // Every one of the parameterizations is clamped at its ends; wrapping would fold the horizon onto the zenith
        // or the sun onto the anti-sun
        pTexture->setAddressMode(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                 VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        return pTexture;
    };

    mpTransmittanceLut = createLut(kTransmittanceWidth, kTransmittanceHeight);
    mpMultiScatterLut = createLut(kMultiScatterWidth, kMultiScatterHeight);
    mpSkyViewLut = createLut(kSkyViewWidth, kSkyViewHeight, kSkyViewSunSlices);

    mpTransmittancePipeline->getShader()->setResource("transmittanceOut", mpTransmittanceLut->getImage());

    auto pMultiScatterShader = mpMultiScatterPipeline->getShader();
    pMultiScatterShader->setResource("transmittanceLut", mpTransmittanceLut);
    pMultiScatterShader->setResource("multiScatterOut", mpMultiScatterLut->getImage());

    auto pSkyViewShader = mpSkyViewPipeline->getShader();
    pSkyViewShader->setResource("transmittanceLut", mpTransmittanceLut);
    pSkyViewShader->setResource("multiScatterLut", mpMultiScatterLut);
    pSkyViewShader->setResource("skyViewOut", mpSkyViewLut->getImage());

    for (auto& pPipeline : {mpTransmittancePipeline, mpMultiScatterPipeline, mpSkyViewPipeline}) {
        pPipeline->getShader()->setResource("sky", mpParamsBuffer);
    }
}

SkyAtmosphere::Params SkyAtmosphere::buildParams() const
{
    return Params{
        .rayleighScattering = mSettings.rayleighStrength * kRayleighScattering,
        .rayleighScaleHeight = glm::max(mSettings.rayleighScaleHeight, 0.01f),
        .ozoneAbsorption = mSettings.ozoneStrength * kOzoneAbsorption,
        .ozoneCenter = kOzoneCenter,
        .groundAlbedo = mSettings.groundAlbedo,
        .ozoneWidth = kOzoneWidth,
        .unused0 = glm::vec3(0.0f),
        .sunIlluminance = mSettings.sunIlluminance,
        .mieScattering = mSettings.mieStrength * kMieScattering,
        .mieAbsorption = mSettings.mieStrength * kMieAbsorption,
        .mieScaleHeight = glm::max(mSettings.mieScaleHeight, 0.01f),
        .miePhaseG = mSettings.miePhaseG,
        .bottomRadius = kBottomRadius,
        .topRadius = kTopRadius,
        // Kept off the surface, where the horizon angle and the shadow test are both degenerate
        .observerAltitude = glm::clamp(mSettings.observerAltitude, 0.001f, kTopRadius - kBottomRadius - 1.0f),
        .sunAngularRadius = glm::radians(0.5f * mSettings.sunAngularDiameter),
        .transmittanceLutSize = glm::vec2(kTransmittanceWidth, kTransmittanceHeight),
        .multiScatterLutSize = glm::vec2(kMultiScatterWidth, kMultiScatterHeight),
        .skyViewLutSize = glm::vec2(kSkyViewWidth, kSkyViewHeight),
        .skyViewSunSlices = static_cast<float>(kSkyViewSunSlices),
        .multiScatterStrength = mSettings.multiScatterStrength,
        .marchSteps = static_cast<float>(glm::max(mSettings.marchSteps, 4)),
        .pad0 = 0.0f,
        .pad1 = 0.0f,
        .pad2 = 0.0f,
    };
}

void SkyAtmosphere::update()
{
    if (!mTablesDirty) {
        return;
    }

    // The parameters and tables are read by the frames still in flight
    Check::Vk(vkQueueWaitIdle(mpDevice->getQueue()));
    Params params = buildParams();
    mpParamsBuffer->copyFromHost(&params, sizeof params);
    buildTables();
    mTablesDirty = false;
}

void SkyAtmosphere::buildTables()
{
    auto toGeneral = [](VkCommandBuffer cmd, ptr<Texture> pTexture) {
        // Every texel is rewritten, so there is nothing worth preserving from the previous contents
        Helpers::imageBarrier(cmd, pTexture->getImage()->getImage(),
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_ACCESS_2_SHADER_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_GENERAL);
    };
    auto toReadOnly = [](VkCommandBuffer cmd, ptr<Texture> pTexture) {
        Helpers::imageBarrier(cmd, pTexture->getImage()->getImage(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    };
    auto dispatch = [](VkCommandBuffer cmd, ptr<ComputePipeline> pPipeline, uint32_t width, uint32_t height,
                       uint32_t depth = 1) {
        pPipeline->bind(cmd);
        pPipeline->getShader()->bindResources(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
        pPipeline->dispatch(cmd, width, height, depth);
    };

    // In dependency order, each table moved back to a sampled layout before the pass that reads it
    VkCommandBuffer cmd = Helpers::cmdBegin(mpDevice);

    toGeneral(cmd, mpTransmittanceLut);
    dispatch(cmd, mpTransmittancePipeline, kTransmittanceWidth, kTransmittanceHeight);
    toReadOnly(cmd, mpTransmittanceLut);

    toGeneral(cmd, mpMultiScatterLut);
    dispatch(cmd, mpMultiScatterPipeline, kMultiScatterWidth, kMultiScatterHeight);
    toReadOnly(cmd, mpMultiScatterLut);

    toGeneral(cmd, mpSkyViewLut);
    dispatch(cmd, mpSkyViewPipeline, kSkyViewWidth, kSkyViewHeight, kSkyViewSunSlices);

    // Read the sky view table back, then leave it for the background pass
    VkImage skyView = mpSkyViewLut->getImage()->getImage();
    Helpers::imageBarrier(cmd, skyView, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Helpers::copyImageToBuffer(cmd, skyView, mpSkyViewStaging->getBuffer(), kSkyViewWidth, kSkyViewHeight,
                               kSkyViewSunSlices);
    Helpers::imageBarrier(cmd, skyView, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // Waits for the queue, so the staging buffer is readable when it returns
    Helpers::cmdEnd(mpDevice, cmd);

    if (const float* pData = static_cast<const float*>(mpSkyViewStaging->getHostMap())) {
        summarizeSkyView(pData);
    } else {
        Log::Error("SkyAtmosphere: could not read back the sky view table, the billboards keep a white ambient");
    }
}

void SkyAtmosphere::summarizeSkyView(const float* pData)
{
    const Params params = buildParams();
    const float viewHeight = params.bottomRadius + params.observerAltitude;
    const float w = static_cast<float>(kSkyViewWidth);
    const float h = static_cast<float>(kSkyViewHeight);

    // Solid angle of a texel: the cosine span of its row times the azimuth span of its column. The table is
    // symmetric about the sun, so half the azimuths cover the whole sky.
    std::vector<float> rowWeight(kSkyViewHeight, 0.0f);
    for (uint32_t j = 0; j < kSkyViewHeight; j++) {
        float cosTop = skyViewZenith(static_cast<float>(j) / h, h, viewHeight, params.bottomRadius);
        float cosBottom = skyViewZenith(static_cast<float>(j + 1) / h, h, viewHeight, params.bottomRadius);
        float cosCentre = skyViewZenith((static_cast<float>(j) + 0.5f) / h, h, viewHeight, params.bottomRadius);
        rowWeight[j] = cosCentre > 0.0f ? std::abs(cosTop - cosBottom) : 0.0f; // Above the horizon only
    }
    std::vector<float> columnWeight(kSkyViewWidth);
    for (uint32_t i = 0; i < kSkyViewWidth; i++) {
        columnWeight[i] = std::abs(skyViewAzimuth(static_cast<float>(i + 1) / w, w) -
                                   skyViewAzimuth(static_cast<float>(i) / w, w));
    }

    mSliceSkyMean.assign(kSkyViewSunSlices, glm::vec3(0.0f));
    for (uint32_t k = 0; k < kSkyViewSunSlices; k++) {
        glm::vec3 sum = glm::vec3(0.0f);
        float weightSum = 0.0f;
        for (uint32_t j = 0; j < kSkyViewHeight; j++) {
            for (uint32_t i = 0; i < kSkyViewWidth; i++) {
                const float* pTexel = &pData[4 * ((static_cast<size_t>(k) * kSkyViewHeight + j) * kSkyViewWidth + i)];
                float weight = rowWeight[j] * columnWeight[i];
                sum += weight * glm::vec3(pTexel[0], pTexel[1], pTexel[2]);
                weightSum += weight;
            }
        }
        mSliceSkyMean[k] = weightSum > 0.0f ? sum / weightSum : glm::vec3(0.0f);
    }

    // Normalized to a sun 45 degrees up, so that the ambient strength of the billboards keeps its meaning when the
    // atmosphere changes
    float reference = luminance(getSkyColor(glm::vec3(0.0f, 1.0f, 1.0f)));
    if (reference > 0.0f) {
        for (auto& c : mSliceSkyMean) {
            c /= reference;
        }
    }
}

glm::vec3 SkyAtmosphere::getSkyColor(glm::vec3 sunDirection) const
{
    if (mSliceSkyMean.empty()) {
        return glm::vec3(1.0f);
    }
    const float slices = static_cast<float>(kSkyViewSunSlices);
    float coord = sunZenithToLutCoord(glm::normalize(sunDirection).y, slices) * slices - 0.5f;
    coord = glm::clamp(coord, 0.0f, slices - 1.0f);
    uint32_t k0 = static_cast<uint32_t>(coord);
    uint32_t k1 = glm::min(k0 + 1, kSkyViewSunSlices - 1);
    return glm::mix(mSliceSkyMean[k0], mSliceSkyMean[k1], coord - static_cast<float>(k0));
}

glm::vec3 SkyAtmosphere::getSunColor(glm::vec3 sunDirection) const
{
    const Params params = buildParams();

    // Transmittance from the observer to the top of the atmosphere, as skyComputeTransmittance in Atmosphere.glsl
    // integrates it, and zero when the planet is in the way
    auto transmittance = [&](float cosZenith) -> glm::vec3 {
        glm::vec3 origin = glm::vec3(0.0f, 0.0f, params.bottomRadius + params.observerAltitude);
        glm::vec3 dir = glm::vec3(std::sqrt(glm::max(1.0f - cosZenith * cosZenith, 0.0f)), 0.0f, cosZenith);

        auto raySphere = [&](float radius) {
            float b = glm::dot(origin, dir);
            float c = glm::dot(origin, origin) - radius * radius;
            float discriminant = b * b - c;
            if (discriminant < 0.0f) {
                return -1.0f;
            }
            discriminant = std::sqrt(discriminant);
            float t0 = -b - discriminant;
            float t1 = -b + discriminant;
            return t1 < 0.0f ? -1.0f : (t0 < 0.0f ? t1 : t0);
        };
        if (raySphere(params.bottomRadius) >= 0.0f) {
            return glm::vec3(0.0f);
        }

        const int steps = 64;
        float dt = raySphere(params.topRadius) / static_cast<float>(steps);
        glm::vec3 opticalDepth = glm::vec3(0.0f);
        for (int i = 0; i < steps; i++) {
            glm::vec3 pos = origin + ((static_cast<float>(i) + 0.5f) * dt) * dir;
            float altitude = glm::max(glm::length(pos) - params.bottomRadius, 0.0f);
            float rayleigh = std::exp(-altitude / params.rayleighScaleHeight);
            float mie = std::exp(-altitude / params.mieScaleHeight);
            float ozone = glm::clamp(1.0f - std::abs(altitude - params.ozoneCenter) / params.ozoneWidth, 0.0f, 1.0f);
            glm::vec3 extinction = params.rayleighScattering * rayleigh +
                                   glm::vec3((params.mieScattering + params.mieAbsorption) * mie) +
                                   params.ozoneAbsorption * ozone;
            opticalDepth += extinction * dt;
        }
        return glm::exp(-opticalDepth);
    };

    return transmittance(glm::normalize(sunDirection).y) / glm::max(transmittance(1.0f), glm::vec3(1e-6f));
}

void SkyAtmosphere::recordBackground(VkCommandBuffer cmd, glm::vec2 viewport, glm::vec3 sunDirection)
{
    PushConstant pushConstant = {
        .sunDirection = sunDirection,
        .exposure = mSettings.exposure,
        .viewport = viewport,
    };

    auto pShader = mpBackgroundPipeline->getShader();
    mpBackgroundPipeline->bind(cmd);
    vkCmdPushConstants(cmd, mpBackgroundPipeline->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pushConstant,
                       &pushConstant);
    pShader->bindResources(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 0);
    pShader->bindResources(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 1);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void SkyAtmosphere::renderGUI()
{
    bool changed = false;

    ImGui::TextDisabled("Hillaire, EGSR 2020. The sun follows the light direction.");

    ImGui::SliderFloat("Exposure", &mSettings.exposure, 0.1f, 20.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    changed |= ImGui::SliderFloat("Sun diameter", &mSettings.sunAngularDiameter, 0.1f, 10.0f, "%.2f deg");

    if (ImGui::TreeNode("Atmosphere")) {
        changed |= ImGui::SliderFloat("Observer altitude", &mSettings.observerAltitude, 0.0f, 20.0f, "%.2f km");
        changed |= ImGui::ColorEdit3("Ground albedo", &mSettings.groundAlbedo.x);
        changed |= ImGui::SliderFloat("Rayleigh strength", &mSettings.rayleighStrength, 0.0f, 4.0f);
        changed |= ImGui::SliderFloat("Rayleigh scale height", &mSettings.rayleighScaleHeight, 1.0f, 20.0f,
                                      "%.1f km");
        changed |= ImGui::SliderFloat("Mie strength", &mSettings.mieStrength, 0.0f, 10.0f);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Aerosols: raising this turns a clear blue sky hazy and white.");
        }
        changed |= ImGui::SliderFloat("Mie scale height", &mSettings.mieScaleHeight, 0.1f, 5.0f, "%.2f km");
        changed |= ImGui::SliderFloat("Mie anisotropy", &mSettings.miePhaseG, 0.0f, 0.95f);
        changed |= ImGui::SliderFloat("Ozone strength", &mSettings.ozoneStrength, 0.0f, 4.0f);
        changed |= ImGui::SliderFloat("Multiple scattering", &mSettings.multiScatterStrength, 0.0f, 2.0f);
        changed |= ImGui::SliderInt("March steps", &mSettings.marchSteps, 4, 128);
        ImGui::TreePop();
    }

    if (changed) {
        mTablesDirty = true;
    }
}
