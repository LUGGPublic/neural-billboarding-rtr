#version 460

#extension GL_GOOGLE_include_directive : require

#include "Extensions.glsl"
#include "MLP.glsl"
#include "Wireframe.glsl"

layout(location = 0) in vec3 billboardCenter;
layout(location = 1) in vec2 billboardTexCoord;

layout(location = 0) out vec4 fragColor;

layout(set = 0, binding = 0) uniform CameraUniformsDynamic {
    mat4 view;
    mat4 view_inv;
    mat4 proj;
    mat4 proj_inv;
} camera;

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

// Must match NeuralBillboarding::PushConstant
layout(push_constant) uniform PushConstant {
    vec3 lightDirection;
    int addResidual; // Tree model only
    vec3 ambientColorMultiplier; // Cloud: the ambient light added to the cloud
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

    vec3 cameraPosition = vec3(camera.view_inv[3].xyz);

    // The network takes directions in Blender's Z-up frame: V is the horizontal direction to the camera, L the
    // light direction
    vec3 V = normalize(vec3(cameraPosition.xz - billboardCenter.xz, 0.0));
    vec3 L = normalize(pushConstant.lightDirection).xzy;

    float inputs[8];
    inputs[0] = billboardTexCoord.x;
    inputs[1] = 1.0 - billboardTexCoord.y;
    inputs[2] = V.x * 0.5 + 0.5;
    inputs[3] = V.y * 0.5 + 0.5;
    inputs[4] = V.z * 0.5 + 0.5;
    inputs[5] = L.x * 0.5 + 0.5;
    inputs[6] = L.y * 0.5 + 0.5;
    inputs[7] = L.z * 0.5 + 0.5;

    float outputs[4];
    mlp_forward(mlp, inputs, outputs);
    vec4 cloud = vec4(outputs[0], outputs[1], outputs[2], outputs[3]);
    cloud = exp(cloud - 3.0); // Output activation, Exp3 in scripts/model.py
    cloud.a = clamp(cloud.a, 0.0, 1.0); // Alpha is an opacity, and the blend factors assume it is in [0, 1]

    // The network outputs premultiplied colour, like the Blender EXRs it was trained on, while the blend state expects
    // straight alpha, so undo the premultiplication. Clamped where alpha is close to zero.
    cloud.rgb = min(cloud.rgb / max(cloud.a, 1e-3), vec3(16.0));

    // Light colour, and an ambient term: a fixed colour grading, or the colour of the sky
    cloud.rgb = cloud.rgb * pushConstant.lightColor + pushConstant.ambientColorMultiplier;

    if (pushConstant.renderMode == 0) {
        fragColor = vec4(linear_to_srgb(cloud.rgb), cloud.a);
    } else if (pushConstant.renderMode == 1) {
        fragColor = vec4(billboardTexCoord, 0.0, 1.0);
    } else if (pushConstant.renderMode == 2) {
        fragColor = vec4(V * 0.5 + 0.5, 1.0);
    } else if (pushConstant.renderMode == 3) {
        fragColor = vec4(L * 0.5 + 0.5, 1.0);
    }

    // Over the shaded cloud, and opaque where the cloud is not, so the whole quad shows
    if (pushConstant.wireframe != 0) {
        fragColor = vec4(mix(fragColor.rgb, WIREFRAME_COLOR, wire), max(fragColor.a, wire));
    }
}
