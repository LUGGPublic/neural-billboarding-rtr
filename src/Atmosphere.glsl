#ifndef ATMOSPHERE_GLSL
#define ATMOSPHERE_GLSL

// Sky and atmosphere model following Sebastien Hillaire, "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique" (EGSR 2020), shared by the look-up table builds (SkyTransmittance.comp, SkyMultiScatter.comp,
// SkyView.comp) and the background pass (Sky.frag).
//
// The medium is the usual Earth model: Rayleigh scattering with an 8 km scale height, Mie scattering and
// absorption with a 1.2 km scale height, and a tent shaped ozone layer that only absorbs. Distances are in
// kilometres and the coefficients are per kilometre, which keeps the exponentials well conditioned.
//
// The aerial perspective volume of Hillaire (2020) is omitted: the scene is far smaller than the atmosphere.
//
// The including shader decides which resources exist by defining, before the include:
//   SKY_SET, SKY_PARAMS_BINDING                 (required)
//   SKY_TRANSMITTANCE_LUT_BINDING               (transmittance look-ups)
//   SKY_MULTISCATTER_LUT_BINDING                (multiple scattering look-ups)
//   SKY_SKYVIEW_LUT_BINDING                     (distant sky look-ups)

const float SKY_PI = 3.14159265358979323846;

// Must match SkyAtmosphere::Params
layout(set = SKY_SET, binding = SKY_PARAMS_BINDING) uniform SkyParams {
    vec3 rayleighScattering; // Per km, at sea level
    float rayleighScaleHeight;

    vec3 ozoneAbsorption; // Per km, at the centre of the layer
    float ozoneCenter;    // km

    vec3 groundAlbedo;
    float ozoneWidth; // km, half width of the tent

    vec3 unused0; // The sun direction is passed to the functions that need it
    float sunIlluminance;

    float mieScattering;
    float mieAbsorption;
    float mieScaleHeight;
    float miePhaseG;

    float bottomRadius; // km, planet surface
    float topRadius;    // km, top of the atmosphere
    float observerAltitude;
    float sunAngularRadius; // Radians

    vec2 transmittanceLutSize;
    vec2 multiScatterLutSize;

    vec2 skyViewLutSize;
    float skyViewSunSlices;
    float multiScatterStrength;

    float marchSteps;
    float pad0;
    float pad1;
    float pad2;
} sky;

// The renderer has Y up, the atmosphere math has Z up. This is a rotation, so applying it to the view direction
// and to the sun direction alike leaves every angle between them unchanged.
vec3 skyToAtmosphere(vec3 dirWorld)
{
    return vec3(dirWorld.x, -dirWorld.z, dirWorld.y);
}

/// Position of the observer, in atmosphere space
vec3 skyObserverPosition()
{
    return vec3(0.0, 0.0, sky.bottomRadius + sky.observerAltitude);
}

// --------------------------------------------------------------------------------------------------
// Medium and phase functions
// --------------------------------------------------------------------------------------------------

struct SkyMedium {
    vec3 scattering;
    vec3 extinction;
    float rayleighDensity;
    float mieDensity;
};

SkyMedium skySampleMedium(float altitude)
{
    float h = max(altitude, 0.0);
    SkyMedium m;
    m.rayleighDensity = exp(-h / sky.rayleighScaleHeight);
    m.mieDensity = exp(-h / sky.mieScaleHeight);
    // Ozone is a layer rather than a decaying density: it peaks part way up and vanishes above and below
    float ozoneDensity = clamp(1.0 - abs(h - sky.ozoneCenter) / sky.ozoneWidth, 0.0, 1.0);

    m.scattering = sky.rayleighScattering * m.rayleighDensity + vec3(sky.mieScattering * m.mieDensity);
    m.extinction = m.scattering + vec3(sky.mieAbsorption * m.mieDensity) + sky.ozoneAbsorption * ozoneDensity;
    return m;
}

float skyRayleighPhase(float cosTheta)
{
    return 3.0 / (16.0 * SKY_PI) * (1.0 + cosTheta * cosTheta);
}

// Cornette-Shanks, the phase function Hillaire uses for the aerosols
float skyMiePhase(float cosTheta, float g)
{
    float k = 3.0 / (8.0 * SKY_PI) * (1.0 - g * g) / (2.0 + g * g);
    float d = max(1.0 + g * g - 2.0 * g * cosTheta, 1e-6);
    return k * (1.0 + cosTheta * cosTheta) / (d * sqrt(d));
}

float skyUniformPhase()
{
    return 1.0 / (4.0 * SKY_PI);
}

/// Distance to the nearest intersection ahead of the ray with a sphere centred on the planet, or -1 if there is
/// none. Origin and direction are in atmosphere space, where the planet sits at the origin.
float skyRaySphere(vec3 origin, vec3 dir, float radius)
{
    float b = dot(origin, dir);
    float c = dot(origin, origin) - radius * radius;
    float discriminant = b * b - c;
    if (discriminant < 0.0) {
        return -1.0;
    }
    discriminant = sqrt(discriminant);
    float t0 = -b - discriminant;
    float t1 = -b + discriminant;
    if (t1 < 0.0) {
        return -1.0;
    }
    return t0 < 0.0 ? t1 : t0;
}

// --------------------------------------------------------------------------------------------------
// Look-up table parameterizations, section 4 of Hillaire (2020)
// --------------------------------------------------------------------------------------------------

// A texel covers a range of parameter values, so a table that has to reach its own end points exactly (the
// horizon in the sky view table, the extremes of the multiple scattering table) has to be addressed by texel
// centre rather than by texel edge.
vec2 skyUnitToSubUv(vec2 u, vec2 size)
{
    return (u + 0.5 / size) * (size / (size + 1.0));
}

vec2 skySubUvToUnit(vec2 u, vec2 size)
{
    return (u - 0.5 / size) * (size / (size - 1.0));
}

// The pair above is Hillaire's, and the two are not exact inverses of each other. The sun zenith axis is written
// and read by different passes that have to agree exactly, so it uses these instead: they place the ends of the
// parameter range on the first and last texel centres, and they invert exactly.
float skyTexelCentreToUnit(float coord, float count)
{
    return (coord * count - 0.5) / max(count - 1.0, 1.0);
}

float skyUnitToTexelCentre(float unit, float count)
{
    return (unit * (count - 1.0) + 0.5) / max(count, 1.0);
}

/// Transmittance table: u follows the distance to the top of the atmosphere along the view ray, v the altitude.
/// Both are stretched so that texels are spent where the transmittance actually varies.
vec2 skyTransmittanceLutUv(float viewHeight, float cosZenith)
{
    float H = sqrt(max(0.0, sky.topRadius * sky.topRadius - sky.bottomRadius * sky.bottomRadius));
    float rho = sqrt(max(0.0, viewHeight * viewHeight - sky.bottomRadius * sky.bottomRadius));

    float discriminant = viewHeight * viewHeight * (cosZenith * cosZenith - 1.0) + sky.topRadius * sky.topRadius;
    float d = max(0.0, -viewHeight * cosZenith + sqrt(max(discriminant, 0.0)));

    float dMin = sky.topRadius - viewHeight;
    float dMax = rho + H;
    return vec2((d - dMin) / max(dMax - dMin, 1e-6), rho / max(H, 1e-6));
}

void skyTransmittanceLutParams(vec2 uv, out float viewHeight, out float cosZenith)
{
    float H = sqrt(max(0.0, sky.topRadius * sky.topRadius - sky.bottomRadius * sky.bottomRadius));
    float rho = H * uv.y;
    viewHeight = sqrt(rho * rho + sky.bottomRadius * sky.bottomRadius);

    float dMin = sky.topRadius - viewHeight;
    float dMax = rho + H;
    float d = dMin + uv.x * (dMax - dMin);
    cosZenith = d == 0.0 ? 1.0 : (H * H - rho * rho - d * d) / (2.0 * viewHeight * d);
    cosZenith = clamp(cosZenith, -1.0, 1.0);
}

/// Multiple scattering table: sun zenith angle against altitude, both linear. The isotropic approximation the
/// table stores has no view dependence, so two dimensions are enough.
vec2 skyMultiScatterLutUv(float viewHeight, float cosSunZenith)
{
    vec2 uv = vec2(cosSunZenith * 0.5 + 0.5,
                   (viewHeight - sky.bottomRadius) / max(sky.topRadius - sky.bottomRadius, 1e-6));
    return skyUnitToSubUv(clamp(uv, 0.0, 1.0), sky.multiScatterLutSize);
}

void skyMultiScatterLutParams(vec2 uv, out float viewHeight, out float cosSunZenith)
{
    uv = skySubUvToUnit(uv, sky.multiScatterLutSize);
    cosSunZenith = clamp(uv.x * 2.0 - 1.0, -1.0, 1.0);
    viewHeight = mix(sky.bottomRadius, sky.topRadius, clamp(uv.y, 0.0, 1.0));
    // Nudged off both boundaries so that the shadow test and the transmittance look-up stay well defined
    viewHeight = clamp(viewHeight, sky.bottomRadius + 0.001, sky.topRadius - 0.001);
}

/// Sky view table: view zenith angle against the azimuth measured from the sun. The zenith mapping is squashed
/// towards the horizon from both sides, which is where the radiance changes fastest, and the azimuth mapping is
/// squashed towards the sun.
void skyViewLutParams(vec2 uv, float viewHeight, out float cosViewZenith, out float cosLightView)
{
    uv = skySubUvToUnit(uv, sky.skyViewLutSize);

    float horizon = sqrt(max(viewHeight * viewHeight - sky.bottomRadius * sky.bottomRadius, 0.0));
    float beta = acos(clamp(horizon / viewHeight, -1.0, 1.0));
    float zenithHorizonAngle = SKY_PI - beta;

    if (uv.y < 0.5) {
        float coord = 1.0 - 2.0 * uv.y;
        coord = 1.0 - coord * coord;
        cosViewZenith = cos(zenithHorizonAngle * coord);
    } else {
        float coord = uv.y * 2.0 - 1.0;
        cosViewZenith = cos(zenithHorizonAngle + beta * coord * coord);
    }

    float coord = uv.x * uv.x;
    cosLightView = -(coord * 2.0 - 1.0);
}

/// Third axis of the sky view table: the sun's elevation (the azimuth is already relative to the sun). The mapping
/// is signed and squeezed towards the horizon, where a degree of sun elevation changes the sky most: the slices
/// nearest the horizon land a twentieth of a degree apart, those near the zenith several degrees.
float skySunZenithToLutCoord(float cosSunZenith)
{
    float unit = 0.5 + 0.5 * sign(cosSunZenith) * sqrt(abs(cosSunZenith));
    return skyUnitToTexelCentre(clamp(unit, 0.0, 1.0), sky.skyViewSunSlices);
}

float skyLutCoordToSunZenith(float coord)
{
    float signed = 2.0 * (skyTexelCentreToUnit(coord, sky.skyViewSunSlices) - 0.5);
    return clamp(sign(signed) * signed * signed, -1.0, 1.0);
}

vec2 skyViewLutUv(bool intersectsGround, float cosViewZenith, float cosLightView, float viewHeight)
{
    float horizon = sqrt(max(viewHeight * viewHeight - sky.bottomRadius * sky.bottomRadius, 0.0));
    float beta = acos(clamp(horizon / viewHeight, -1.0, 1.0));
    float zenithHorizonAngle = SKY_PI - beta;

    vec2 uv;
    if (!intersectsGround) {
        float coord = acos(clamp(cosViewZenith, -1.0, 1.0)) / max(zenithHorizonAngle, 1e-6);
        uv.y = 0.5 * (1.0 - sqrt(max(1.0 - coord, 0.0)));
    } else {
        float coord = (acos(clamp(cosViewZenith, -1.0, 1.0)) - zenithHorizonAngle) / max(beta, 1e-6);
        uv.y = 0.5 * sqrt(max(coord, 0.0)) + 0.5;
    }
    uv.x = sqrt(max(-cosLightView * 0.5 + 0.5, 0.0));

    return skyUnitToSubUv(uv, sky.skyViewLutSize);
}

// --------------------------------------------------------------------------------------------------
// Table look-ups
// --------------------------------------------------------------------------------------------------

#ifdef SKY_TRANSMITTANCE_LUT_BINDING
layout(set = SKY_SET, binding = SKY_TRANSMITTANCE_LUT_BINDING) uniform sampler2D transmittanceLut;

/// Transmittance from a point in the atmosphere to the top of it, along the given direction
vec3 skyTransmittanceToTop(vec3 pos, vec3 dir)
{
    float viewHeight = length(pos);
    float cosZenith = dot(pos / viewHeight, dir);
    return texture(transmittanceLut, skyTransmittanceLutUv(viewHeight, cosZenith)).rgb;
}
#endif

#ifdef SKY_MULTISCATTER_LUT_BINDING
layout(set = SKY_SET, binding = SKY_MULTISCATTER_LUT_BINDING) uniform sampler2D multiScatterLut;

/// Luminance that has already been scattered several times, per unit of scattering coefficient
vec3 skyMultiScattering(float viewHeight, float cosSunZenith)
{
    return texture(multiScatterLut, skyMultiScatterLutUv(viewHeight, cosSunZenith)).rgb;
}
#endif

// --------------------------------------------------------------------------------------------------
// Transmittance, computed rather than looked up. Only the table build needs this.
// --------------------------------------------------------------------------------------------------

vec3 skyComputeTransmittance(float viewHeight, float cosZenith, int steps)
{
    vec3 origin = vec3(0.0, 0.0, viewHeight);
    vec3 dir = vec3(sqrt(max(1.0 - cosZenith * cosZenith, 0.0)), 0.0, cosZenith);

    float tMax = skyRaySphere(origin, dir, sky.topRadius);
    if (tMax <= 0.0) {
        return vec3(1.0);
    }

    float dt = tMax / float(steps);
    vec3 opticalDepth = vec3(0.0);
    for (int i = 0; i < steps; i++) {
        vec3 pos = origin + ((float(i) + 0.5) * dt) * dir;
        opticalDepth += skySampleMedium(length(pos) - sky.bottomRadius).extinction * dt;
    }
    return exp(-opticalDepth);
}

// --------------------------------------------------------------------------------------------------
// The scattering integral, section 3 of Hillaire (2020)
// --------------------------------------------------------------------------------------------------

struct SkyIntegration {
    /// Luminance reaching the ray origin
    vec3 luminance;
    /// How much of an isotropic unit radiance the ray scatters back towards its origin. Only the multiple
    /// scattering table build uses it, to sum the infinite series of scattering orders in closed form.
    vec3 multiScatterAs1;
};

/// March the ray and gather what the sun scatters towards it. The table builds differ only in the flags they pass.
///
/// The medium is treated as constant over a step, so each segment is integrated analytically instead of being
/// approximated by the value at its sample point, which keeps the step count low.
///
/// The illuminance is a parameter because the multiple scattering table is built at unit illuminance and scaled
/// when it is looked up.
SkyIntegration skyIntegrateScattering(vec3 origin, vec3 dir, vec3 sunDir, float illuminance, int steps,
                                      bool ground, bool anisotropicPhase, bool multiScattering)
{
    SkyIntegration result;
    result.luminance = vec3(0.0);
    result.multiScatterAs1 = vec3(0.0);

    float tTop = skyRaySphere(origin, dir, sky.topRadius);
    if (tTop <= 0.0) {
        return result; // Looking away from the atmosphere entirely
    }
    float tGround = skyRaySphere(origin, dir, sky.bottomRadius);
    bool hitsGround = tGround > 0.0;
    float tMax = hitsGround ? min(tTop, tGround) : tTop;

    float cosTheta = dot(dir, sunDir);
    float phaseR = anisotropicPhase ? skyRayleighPhase(cosTheta) : skyUniformPhase();
    float phaseM = anisotropicPhase ? skyMiePhase(cosTheta, sky.miePhaseG) : skyUniformPhase();

    vec3 throughput = vec3(1.0);
    float dt = tMax / float(steps);

    for (int i = 0; i < steps; i++) {
        vec3 pos = origin + ((float(i) + 0.5) * dt) * dir;
        float viewHeight = length(pos);
        vec3 up = pos / viewHeight;

        SkyMedium medium = skySampleMedium(viewHeight - sky.bottomRadius);
        vec3 stepTransmittance = exp(-medium.extinction * dt);
        vec3 safeExtinction = max(medium.extinction, vec3(1e-9));

        vec3 inScattered = vec3(0.0);

#ifdef SKY_TRANSMITTANCE_LUT_BINDING
        // The planet blocks the sun below its own horizon, which the transmittance table cannot express on its own
        float sunVisibility = skyRaySphere(pos, sunDir, sky.bottomRadius) >= 0.0 ? 0.0 : 1.0;
        vec3 sunTransmittance =
            texture(transmittanceLut, skyTransmittanceLutUv(viewHeight, dot(up, sunDir))).rgb;

        vec3 phaseTimesScattering = sky.rayleighScattering * medium.rayleighDensity * phaseR +
                                    vec3(sky.mieScattering * medium.mieDensity) * phaseM;
        inScattered += sunVisibility * sunTransmittance * phaseTimesScattering;
#endif

#ifdef SKY_MULTISCATTER_LUT_BINDING
        if (multiScattering) {
            inScattered +=
                sky.multiScatterStrength * skyMultiScattering(viewHeight, dot(up, sunDir)) * medium.scattering;
        }
#endif

        vec3 source = illuminance * inScattered;

        // Analytic integration of a segment with a constant source and extinction
        result.luminance += throughput * (source - source * stepTransmittance) / safeExtinction;
        result.multiScatterAs1 +=
            throughput * (medium.scattering - medium.scattering * stepTransmittance) / safeExtinction;

        throughput *= stepTransmittance;
    }

#ifdef SKY_TRANSMITTANCE_LUT_BINDING
    if (ground && hitsGround) {
        // Light reflected by the ground (Lambertian, groundAlbedo)
        vec3 pos = origin + tMax * dir;
        vec3 up = normalize(pos);
        float cosSun = max(dot(up, sunDir), 0.0);
        vec3 sunTransmittance =
            texture(transmittanceLut, skyTransmittanceLutUv(length(pos), dot(up, sunDir))).rgb;
        result.luminance += illuminance * throughput * sunTransmittance * cosSun * sky.groundAlbedo / SKY_PI;
    }
#endif

    return result;
}

// --------------------------------------------------------------------------------------------------
// Sky radiance for a view ray
// --------------------------------------------------------------------------------------------------

#ifdef SKY_SKYVIEW_LUT_BINDING
layout(set = SKY_SET, binding = SKY_SKYVIEW_LUT_BINDING) uniform sampler3D skyViewLut;

/// Sky radiance (without the sun disk) arriving from a direction, seen from the observer altitude, for any sun
/// direction
vec3 skyLookUpRadiance(vec3 dirWorld, vec3 sunDirWorld)
{
    vec3 dir = normalize(skyToAtmosphere(dirWorld));
    vec3 sunDir = normalize(skyToAtmosphere(sunDirWorld));
    vec3 pos = skyObserverPosition();

    float viewHeight = length(pos);
    vec3 up = pos / viewHeight;

    float cosViewZenith = dot(dir, up);

    // Azimuth of the sun, measured in the plane the view ray spans with the zenith
    vec3 side = normalize(cross(up, dir));
    vec3 forward = normalize(cross(side, up));
    vec2 sunOnPlane = normalize(vec2(dot(sunDir, forward), dot(sunDir, side)));

    bool intersectsGround = skyRaySphere(pos, dir, sky.bottomRadius) >= 0.0;
    vec2 uv = skyViewLutUv(intersectsGround, cosViewZenith, sunOnPlane.x, viewHeight);
    float w = skySunZenithToLutCoord(dot(up, sunDir));

    return texture(skyViewLut, vec3(uv, w)).rgb;
}
#endif

#ifdef SKY_TRANSMITTANCE_LUT_BINDING
// --------------------------------------------------------------------------------------------------
// Sun disk
// --------------------------------------------------------------------------------------------------

float skySunCosRadius()
{
    return cos(sky.sunAngularRadius);
}

float skySunSolidAngle()
{
    return 2.0 * SKY_PI * (1.0 - skySunCosRadius());
}

/// The limb of the disk is smoothed over the outer 2% of its radius against aliasing. This factor restores the
/// energy the ramp removes: a smoothstep integrates to half of its span, so over a cone uniform in solid angle the
/// fraction that remains is (1 - (cosR + cosRamp) / 2) / (1 - cosR).
float skySunEdgeNormalization()
{
    float cosRadius = skySunCosRadius();
    float cosRamp = cos(0.98 * sky.sunAngularRadius);
    float survived = (1.0 - 0.5 * (cosRadius + cosRamp)) / max(1.0 - cosRadius, 1e-12);
    return 1.0 / max(survived, 1e-6);
}

/// Luminance of the sun disk, spread over its solid angle so that the disk carries exactly the illuminance the
/// model was given. Zero when the planet is in the way.
vec3 skySunDiskRadiance(vec3 dirWorld, vec3 sunDirWorld)
{
    vec3 dir = normalize(skyToAtmosphere(dirWorld));
    vec3 sunDir = normalize(skyToAtmosphere(sunDirWorld));
    vec3 pos = skyObserverPosition();

    float cosTheta = dot(dir, sunDir);
    float cosRadius = skySunCosRadius();
    if (cosTheta <= cosRadius) {
        return vec3(0.0);
    }
    if (skyRaySphere(pos, dir, sky.bottomRadius) >= 0.0) {
        return vec3(0.0);
    }

    float edge = smoothstep(cosRadius, cos(0.98 * sky.sunAngularRadius), cosTheta);
    return edge * skySunEdgeNormalization() * sky.sunIlluminance / skySunSolidAngle() *
           skyTransmittanceToTop(pos, dir);
}
#endif

#endif // ATMOSPHERE_GLSL
