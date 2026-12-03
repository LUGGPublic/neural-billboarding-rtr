#pragma once

#include "Mandrill.h"

using namespace Mandrill;

/// Parameterized sky following Sebastien Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering
/// Technique" (EGSR 2020). The sun follows the light direction of the billboards.
///
/// Three look-up tables are built, each by one compute dispatch: transmittance (256 x 64), multiple scattering
/// (32 x 32), and the distant sky as seen from the ground (192 x 108, for 32 sun elevations). None of them depends on
/// where the sun is, so moving the light is free; they are only rebuilt when the atmosphere settings change.
class SkyAtmosphere
{
public:
    SkyAtmosphere(const SkyAtmosphere&) = delete;
    SkyAtmosphere& operator=(const SkyAtmosphere&) = delete;

    static constexpr uint32_t kTransmittanceWidth = 256;
    static constexpr uint32_t kTransmittanceHeight = 64;
    static constexpr uint32_t kMultiScatterWidth = 32;
    static constexpr uint32_t kMultiScatterHeight = 32;
    static constexpr uint32_t kSkyViewWidth = 192;
    static constexpr uint32_t kSkyViewHeight = 108;
    static constexpr uint32_t kSkyViewSunSlices = 32;

    /// Earth, as Hillaire (2020) parameterizes it. Coefficients are per kilometre at sea level.
    static constexpr float kBottomRadius = 6360.0f;
    static constexpr float kTopRadius = 6460.0f;
    static inline const glm::vec3 kRayleighScattering = glm::vec3(5.802e-3f, 13.558e-3f, 33.100e-3f);
    static constexpr float kMieScattering = 3.996e-3f;
    static constexpr float kMieAbsorption = 4.440e-3f;
    static inline const glm::vec3 kOzoneAbsorption = glm::vec3(0.650e-3f, 1.881e-3f, 0.085e-3f);
    static constexpr float kOzoneCenter = 25.0f;
    static constexpr float kOzoneWidth = 15.0f;

    /// Uniform block shared by every sky shader, laid out to match SkyParams in Atmosphere.glsl
    struct Params {
        glm::vec3 rayleighScattering;
        float rayleighScaleHeight;

        glm::vec3 ozoneAbsorption;
        float ozoneCenter;

        glm::vec3 groundAlbedo;
        float ozoneWidth;

        glm::vec3 unused0; // The sun direction is passed per draw, see PushConstant
        float sunIlluminance;

        float mieScattering;
        float mieAbsorption;
        float mieScaleHeight;
        float miePhaseG;

        float bottomRadius;
        float topRadius;
        float observerAltitude;
        float sunAngularRadius;

        glm::vec2 transmittanceLutSize;
        glm::vec2 multiScatterLutSize;

        glm::vec2 skyViewLutSize;
        float skyViewSunSlices;
        float multiScatterStrength;

        float marchSteps;
        float pad0;
        float pad1;
        float pad2;
    };
    static_assert(sizeof(Params) == 144, "Params must match the SkyParams block in Atmosphere.glsl");
    static_assert(offsetof(Params, sunIlluminance) == 60 && offsetof(Params, transmittanceLutSize) == 96);

    /// Must match the push constant of Sky.frag
    struct PushConstant {
        glm::vec3 sunDirection;
        float exposure;
        glm::vec2 viewport;
    };

    /// The knobs the GUI offers. Rayleigh, Mie and ozone are scaled against the Earth values above, which keeps the
    /// colour of a clear sky physical while still allowing a hazier or thinner atmosphere.
    struct Settings {
        float sunIlluminance = 5.0f;
        float sunAngularDiameter = 2.0f; // Degrees; the real sun is 0.545, which is a few pixels on screen
        float observerAltitude = 0.2f;   // km above the surface
        glm::vec3 groundAlbedo = glm::vec3(0.3f);

        float rayleighStrength = 1.0f;
        float rayleighScaleHeight = 8.0f;

        float mieStrength = 1.0f;
        float mieScaleHeight = 1.2f;
        float miePhaseG = 0.8f;

        float ozoneStrength = 1.0f;

        float multiScatterStrength = 1.0f;
        int marchSteps = 32;

        /// Scale of the radiance before it is compressed into the displayable range, see Sky.frag
        float exposure = 4.0f;
    };

    SkyAtmosphere(ptr<Device> pDevice, ptr<Pass> pPass, ptr<Camera> pCamera);

    /// Rebuild the tables if a setting changed. Waits for the queue, so call it outside command recording.
    void update();

    /// Draw the sky as the background, inside the pass. The sun is a direction towards it in world space (Y up).
    void recordBackground(VkCommandBuffer cmd, glm::vec2 viewport, glm::vec3 sunDirection);

    /// Colour of the sunlight that reaches the ground, relative to a sun at the zenith: white at noon, orange towards
    /// the horizon and black below it. The billboards are trained under white light, and their output is linear in
    /// the light, so multiplying it by this colour lights them by the sun of the sky.
    glm::vec3 getSunColor(glm::vec3 sunDirection) const;

    /// Mean radiance of the sky above the horizon for a sun in this direction, scaled so that its luminance is one
    /// for a sun 45 degrees up. Ambient light for the billboards.
    glm::vec3 getSkyColor(glm::vec3 sunDirection) const;

    void renderGUI();

private:
    void createPipelines();
    void createLuts();
    void buildTables();
    /// Mean sky radiance above the horizon for every sun slice of the sky view table, from its read back contents
    void summarizeSkyView(const float* pData);
    Params buildParams() const;

    ptr<Device> mpDevice;
    ptr<Pass> mpPass;
    ptr<Camera> mpCamera;

    ptr<ComputePipeline> mpTransmittancePipeline;
    ptr<ComputePipeline> mpMultiScatterPipeline;
    ptr<ComputePipeline> mpSkyViewPipeline;
    ptr<Pipeline> mpBackgroundPipeline;

    ptr<Texture> mpTransmittanceLut;
    ptr<Texture> mpMultiScatterLut;
    ptr<Texture> mpSkyViewLut;

    ptr<Buffer> mpParamsBuffer;
    ptr<Buffer> mpSkyViewStaging;

    std::vector<glm::vec3> mSliceSkyMean; // Per sun slice of the sky view table, normalized as getSkyColor() returns

    Settings mSettings;
    bool mTablesDirty = true;
};
