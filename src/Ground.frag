#version 460

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec2 inTexCoord;
layout(location = 2) in vec3 inTangent;
layout(location = 3) in vec3 inBinormal;
layout(location = 4) in vec3 inWorldPosition;

layout(location = 0) out vec4 fragColor;

layout(set = 0, binding = 0) uniform CameraUniformsDynamic {
    mat4 view;
    mat4 view_inv;
    mat4 proj;
    mat4 proj_inv;
} camera;

layout(set = 2, binding = 0) uniform sampler2D forestLeavesDiff;
layout(set = 2, binding = 1) uniform sampler2D forestLeavesNorm;
layout(set = 2, binding = 2) uniform sampler2D brownMudDiff;
layout(set = 2, binding = 3) uniform sampler2D brownMudNorm;
layout(set = 2, binding = 4) uniform sampler2D brownMudMask;
layout(set = 2, binding = 5) uniform sampler2D lichenRockDiff;
layout(set = 2, binding = 6) uniform sampler2D lichenRockNorm;
layout(set = 2, binding = 7) uniform sampler2D lichenRockMask;
// Fraction of the sunlight that the trees let through, over the ground seen from above, which spans [-500, 500]^2.
// Built by NeuralBillboarding::updateTreeShadowMask(), and all ones without tree shadows.
layout(set = 2, binding = 8) uniform sampler2D treeShadow;

// Must match PushConstantGround in NeuralBillboarding.cpp
layout(push_constant) uniform PushConstant {
    vec3 sunDirection; // Towards the sun, world space: the opposite of the light direction of the billboards
    int _padding0;
    vec3 sunColor;     // White, or the colour of the sunlight of the sky
    int _padding1;
    vec3 ambientColor; // Light from the sky, a constant or the colour of the sky
    int _padding2;
} pushConstant;

vec3 srgb_to_linear(vec3 color)
{
    return mix(color / 12.92, pow((color + 0.055) / 1.055, vec3(2.4)), step(0.04045, color));
}

vec3 linear_to_srgb(vec3 color)
{
    return mix(12.92 * color, 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, color));
}

void main() {
    float textureScale = 100.0; // Repetitions of the detail textures across the ground
    vec2 uv = inTexCoord * textureScale;

    // The normal maps are in tangent space with OpenGL's convention (green up), and the albedo textures in sRGB
    vec3 normalFL = texture(forestLeavesNorm, uv).rgb * 2.0 - 1.0;
    vec3 albedoFL = srgb_to_linear(texture(forestLeavesDiff, uv).rgb);

    vec3 normalMB = texture(brownMudNorm, uv).rgb * 2.0 - 1.0;
    vec3 albedoMB = srgb_to_linear(texture(brownMudDiff, uv).rgb);
    float maskMB = texture(brownMudMask, inTexCoord).r;

    vec3 normalLR = texture(lichenRockNorm, uv).rgb * 2.0 - 1.0;
    vec3 albedoLR = srgb_to_linear(texture(lichenRockDiff, uv).rgb);
    float maskLR = texture(lichenRockMask, inTexCoord).r;

    vec3 albedo = mix(albedoFL, mix(albedoMB, albedoLR, maskLR), maskMB);
    vec3 normalTS = normalize(mix(normalFL, mix(normalMB, normalLR, maskLR), maskMB));

    // From tangent space onto the terrain's own surface, so that slopes facing the sun are lit
    // Mandrill's tangents are per triangle while the normals are smooth, so the frame is made orthonormal around the
    // normal, keeping the handedness of the texture coordinates
    vec3 N = normalize(inNormal);
    vec3 T = normalize(inTangent - N * dot(N, inTangent));
    vec3 B = cross(N, T) * (dot(cross(N, T), inBinormal) < 0.0 ? -1.0 : 1.0);
    mat3 TBN = mat3(T, B, N);
    vec3 normal = normalize(TBN * normalTS);

    // Lambertian: the sun, which the trees shadow, and the sky as a constant ambient light
    float cosSun = max(dot(normal, normalize(pushConstant.sunDirection)), 0.0);
    float sunlight = texture(treeShadow, inWorldPosition.xz / 1000.0 + 0.5).r; // 1000 = kGroundScale
    vec3 radiance = albedo * (pushConstant.sunColor * cosSun * sunlight + pushConstant.ambientColor);

    fragColor = vec4(linear_to_srgb(radiance), 1.0);
}
