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
layout(location = 1) in vec2 vertexTextureCoord;

layout(location = 0) out vec3 billboardCenter;
layout(location = 1) out vec2 billboardTexCoord;

void main() {
    // Facing the camera, with the camera's up and right vectors
    vec3 cameraRight = vec3(camera.view[0][0], camera.view[1][0], camera.view[2][0]);
    vec3 cameraUp = vec3(camera.view[0][1], camera.view[1][1], camera.view[2][1]);
    vec3 center = mesh.model[3].xyz;
    vec2 size = vec2(mesh.model[0][0], mesh.model[1][1]);
    vec3 vertexPosition_world = center + cameraRight * vertexPosition.x * size.x + cameraUp * vertexPosition.y * size.y;

    billboardCenter = center;
    billboardTexCoord = vertexTextureCoord;

    gl_Position = camera.proj * camera.view * vec4(vertexPosition_world, 1.0);
}
