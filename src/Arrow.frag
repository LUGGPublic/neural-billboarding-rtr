#version 460

layout(location = 0) in vec2 texCoord;

layout(location = 0) out vec4 fragColor;

layout(set = 0, binding = 0) uniform CameraUniformsDynamic {
    mat4 view;
    mat4 view_inv;
    mat4 proj;
    mat4 proj_inv;
} camera;

// Must match PushConstantMisc in NeuralBillboarding.cpp
layout(push_constant) uniform PushConstant {
    vec3 color;
    int _padding0;
    vec2 viewport;
    int _padding1;
    int _padding2;
} pushConstant;

void main() {
    fragColor = vec4(pushConstant.color, 1.0);
}
