#version 460

layout(set = 0, binding = 0) uniform CameraUniformsDynamic {
    mat4 view;
    mat4 view_inv;
    mat4 proj;
    mat4 proj_inv;
} camera;

layout(set = 1, binding = 0) uniform MeshUniformsDynamic {
    mat4 model;
} mesh;

layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexNormal;
layout(location = 2) in vec2 vertexTextureCoord;
layout(location = 3) in vec3 vertexTangent;
layout(location = 4) in vec3 vertexBinormal;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec2 outTexCoord;
layout(location = 2) out vec3 outTangent;
layout(location = 3) out vec3 outBinormal;
layout(location = 4) out vec3 outWorldPosition;

void main() {
    // The tangent frame in world space, so that the normal maps can be put on the slopes of the terrain
    mat3 normalMatrix = transpose(inverse(mat3(mesh.model)));
    outNormal = normalize(normalMatrix * vertexNormal);
    outTangent = normalize(mat3(mesh.model) * vertexTangent);
    outBinormal = normalize(mat3(mesh.model) * vertexBinormal);
    outTexCoord = vertexTextureCoord;

    vec4 worldPosition = mesh.model * vec4(vertexPosition, 1.0);
    outWorldPosition = worldPosition.xyz;
    gl_Position = camera.proj * camera.view * worldPosition;
}
