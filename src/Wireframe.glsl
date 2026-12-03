#ifndef WIREFRAME_GLSL
#define WIREFRAME_GLSL

// The wireframe of a billboard, drawn from its UV coordinates instead of with line rasterization: the edges of the
// quad and the diagonal between its two triangles. The quad's indices (0 1 3, 0 3 2 in createQuad) split it from UV
// (0, 0) to (1, 1). The derivatives keep the lines about the same width in pixels at any distance, so this has to be
// called before any discard.

const vec3 WIREFRAME_COLOR = vec3(1.0, 0.55, 0.1); // Display colour, already in sRGB
const float WIREFRAME_WIDTH = 4.5;                  // Pixels

/// Coverage of the wireframe at a fragment, 1 on a line and 0 away from it
float wireframe(vec2 uv)
{
    vec2 border = min(uv, 1.0 - uv) / max(fwidth(uv), vec2(1e-6));
    float diagonal = abs(uv.x - uv.y) / max(fwidth(uv.x - uv.y), 1e-6);
    float distance = min(min(border.x, border.y), diagonal);
    return 1.0 - smoothstep(0.5 * WIREFRAME_WIDTH - 0.5, 0.5 * WIREFRAME_WIDTH + 0.5, distance);
}

#endif // WIREFRAME_GLSL
