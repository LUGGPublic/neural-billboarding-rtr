#version 460

// Sky background from the sky view table, with the sun disk where the light comes from. The alternative to
// Environment.frag, which draws an environment map.
//
// The frame has no tone mapping pass, so the sky radiance is exposed and compressed (1 - exp(-k L)) here, which
// saturates the sun disk to white instead of clipping the whole sky.

layout(location = 0) in vec2 inTexCoord;

layout(location = 0) out vec4 fragColor;

layout(set = 0, binding = 0) uniform CameraUniformsDynamic {
    mat4 view;
    mat4 view_inv;
    mat4 proj;
    mat4 proj_inv;
} camera;

#define SKY_SET 1
#define SKY_PARAMS_BINDING 0
#define SKY_TRANSMITTANCE_LUT_BINDING 1
#define SKY_SKYVIEW_LUT_BINDING 2
#include "Atmosphere.glsl"

// Must match SkyAtmosphere::PushConstant. The sun is a push constant so that it can change every frame.
layout(push_constant) uniform PushConstant {
    vec3 sunDirection; // Towards the sun, world space
    float exposure;
    vec2 viewport;
} pushConstant;

vec3 linear_to_srgb(vec3 color)
{
    return mix(12.92 * color, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, color));
}

void main()
{
    const vec2 ray_nds = 2.0 * gl_FragCoord.xy / pushConstant.viewport - 1.0;
    const vec4 ray_clip = vec4(ray_nds, -1.0, 1.0);
    vec4 ray_view = camera.proj_inv * ray_clip;
    ray_view = vec4(ray_view.xy, -1.0, 0.0);
    vec3 ray_world = normalize((camera.view_inv * ray_view).xyz);

    vec3 sunDirection = normalize(pushConstant.sunDirection);
    vec3 radiance = skyLookUpRadiance(ray_world, sunDirection) + skySunDiskRadiance(ray_world, sunDirection);
    vec3 color = 1.0 - exp(-pushConstant.exposure * radiance);
    fragColor = vec4(linear_to_srgb(color), 1.0);
}
