#version 460

#extension GL_GOOGLE_include_directive : require

layout(set = 0, binding = 0) uniform CameraUniformsDynamic {
    mat4 view;
    mat4 view_inv;
    mat4 proj;
    mat4 proj_inv;
} camera;

layout(set = 1, binding = 0) uniform MeshUniformsDynamic {
    mat4 model;
} mesh;

layout(set = 3, binding = 0) uniform sampler2D heightMap; // Heights of the ground mesh, see GroundHeight.glsl

#include "GroundHeight.glsl"

layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec2 vertexTextureCoord;

layout(location = 1) out vec2 billboardTexCoord;
layout(location = 2) out vec3 billboardTangent;
layout(location = 3) out vec3 billboardBinormal;
layout(location = 4) out vec3 billboardNormal;

void main() {
    // Upright, turning about the vertical axis to face the camera
    vec3 cameraRight = vec3(camera.view[0][0], camera.view[1][0], camera.view[2][0]);
    vec3 cameraUp = vec3(0.0, 1.0, 0.0);

    // Standing on the ground, with the model's offset above it
    vec3 origin = mesh.model[3].xyz;
    origin.y += groundHeight(heightMap, origin.xz);

    vec2 size = vec2(mesh.model[0][0], mesh.model[1][1]);
    vec3 vertexPosition_world = origin + cameraRight * vertexPosition.x * size.x + cameraUp * vertexPosition.y * size.y;

    billboardTexCoord = vertexTextureCoord;

    vec3 V = (camera.view_inv * vec4(0.0, 0.0, 1.0, 0.0)).xyz;
    billboardNormal = normalize(vec3(V.x, 0.0, V.z));
    billboardTangent = cameraRight;
    billboardBinormal = cameraUp;

    gl_Position = camera.proj * camera.view * vec4(vertexPosition_world, 1.0);
}
