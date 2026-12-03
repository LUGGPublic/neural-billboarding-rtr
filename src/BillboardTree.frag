#version 460

#extension GL_GOOGLE_include_directive : require

#include "Extensions.glsl"
#include "MLP.glsl"
#include "Wireframe.glsl"

layout(location = 1) in vec2 billboardTexCoord;
layout(location = 2) in vec3 billboardTangent;
layout(location = 3) in vec3 billboardBinormal;
layout(location = 4) in vec3 billboardNormal;

layout(location = 0) out vec4 fragColor;

// Must match BufferAddressMLP in MLP.h
#ifdef USE_COOP_VECTOR
layout(set = 2, binding = 0, scalar) readonly buffer Locations0 {
    uvec2 params;
    uvec2 weightOffsets;
    uvec2 biasOffsets;
    uvec2 hashTable;
    uvec2 hashLevelOffsets;
} locMlp;
#else
layout(set = 2, binding = 0, scalar) readonly buffer Locations0 {
    uvec2 weights;
    uvec2 biases;
} locMlp;
#endif

layout(set = 3, binding = 1) uniform sampler2D albedoTexture;
layout(set = 3, binding = 2) uniform sampler2D normalTexture;

// Must match NeuralBillboarding::PushConstant
layout(push_constant) uniform PushConstant {
    vec3 lightDirection;
    int addResidual;
    vec3 ambientColorMultiplier; // The fitted ambient coefficient k_a
    int renderMode;
    vec3 lightColor; // Colour of the sunlight; the output is linear in the light
    int wireframe;   // Draw the wireframe over the billboard
} pushConstant;

vec3 linear_to_srgb(vec3 color)
{
    vec3 low = 12.92 * color;
    vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - vec3(0.055);
    return mix(low, high, step(vec3(0.0031308), color));
}

void main() {
#ifdef USE_COOP_VECTOR
    MLP mlp = MLP(locMlp.params, locMlp.weightOffsets, locMlp.biasOffsets, locMlp.hashTable, locMlp.hashLevelOffsets);
#else
    MLP mlp = MLP(locMlp.weights, locMlp.biases);
#endif

    // The wireframe on its own shows the quads and nothing else, without evaluating the MLP
    float wire = wireframe(billboardTexCoord);
    if (pushConstant.renderMode == 4) {
        if (wire <= 0.0) {
            discard;
        }
        fragColor = vec4(WIREFRAME_COLOR, wire);
        return;
    }

    vec3 N = normalize(texture(normalTexture, billboardTexCoord).xyz * 2.0 - 1.0);
    vec3 L = normalize(pushConstant.lightDirection);

    // Light direction in the frame of the training images (Blender), via the billboard's tangent frame
    mat3 baseChange = mat3(vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, -1.0), vec3(-1.0, 0.0, 0.0));
    mat3 TBN = mat3(normalize(billboardTangent), normalize(billboardBinormal), normalize(billboardNormal));
    L = baseChange * inverse(TBN) * L;

    vec4 albedo = texture(albedoTexture, billboardTexCoord);

    // Outside the leaves, the wireframe overlay still draws the edges of the quad. Those fragments go through the MLP
    // like the others and take the wireframe colour at the end: the cooperative vector MLP needs the whole subgroup,
    // so there is no early return.
    bool outside = albedo.a < 0.5;
    if (outside && !(pushConstant.wireframe != 0 && wire > 0.0)) {
        discard;
    }

    vec3 diffuse = albedo.rgb * max(dot(N, L), 0.0);
    diffuse += pushConstant.ambientColorMultiplier * albedo.rgb;

    float inputs[8];
    inputs[0] = billboardTexCoord.x;
    inputs[1] = 1.0 - billboardTexCoord.y;
    inputs[2] = -L.x * 0.5 + 0.5;
    inputs[3] = -L.y * 0.5 + 0.5;
    inputs[4] = -L.z * 0.5 + 0.5;
    inputs[5] = diffuse.r;
    inputs[6] = diffuse.g;
    inputs[7] = diffuse.b;

    // Without the residual the MLP is skipped, so the diffuse billboard can be timed on its own (uniform branch)
    vec3 residual = vec3(0.0);
    if (pushConstant.addResidual != 0) {
        float outputs[4];
        mlp_forward(mlp, inputs, outputs);
        residual = vec3(outputs[0], outputs[1], outputs[2]);
    }
    vec4 color = vec4((diffuse.rgb + residual) * pushConstant.lightColor, albedo.a);

    if (pushConstant.renderMode == 0) {
        // The albedo texture and the training references are premultiplied by the leaf coverage; un-premultiply
        vec3 straight = color.rgb / max(albedo.a, 1e-3);
        // The tree pipeline neither blends nor uses alpha-to-coverage, so this alpha (the coverage sharpened to a
        // one-pixel edge) only ends up in the alpha channel of the colour attachment
        float alpha = (color.a - 0.75) / max(fwidth(color.a), 0.0001) + 0.5;
        fragColor = vec4(linear_to_srgb(straight), alpha);
    } else if (pushConstant.renderMode == 1) {
        fragColor = vec4(billboardTexCoord, 0.0, 1.0);
    } else if (pushConstant.renderMode == 2) {
        fragColor.rgb = N * 0.5 + 0.5;
        fragColor.a = albedo.a;
    } else if (pushConstant.renderMode == 3) {
        fragColor = vec4(L * 0.5 + 0.5, 1.0);
    }

    if (outside) {
        fragColor = vec4(WIREFRAME_COLOR, wire); // Drawn opaque, as the pipeline does not blend
    } else if (pushConstant.wireframe != 0) {
        fragColor = vec4(mix(fragColor.rgb, WIREFRAME_COLOR, wire), max(fragColor.a, wire));
    }
}
