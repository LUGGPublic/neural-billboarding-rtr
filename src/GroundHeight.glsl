#ifndef GROUND_HEIGHT_GLSL
#define GROUND_HEIGHT_GLSL

// Height of the ground under a point, from the texture that NeuralBillboarding::createGroundHeightTexture() builds
// from the vertices of the ground mesh: one texel per vertex of its regular grid, which spans [-500, 500]^2 in world
// space.
// Texel centres are put on the vertices, so bilinear filtering follows the mesh between them.
float groundHeight(sampler2D heights, vec2 xz)
{
    vec2 n = vec2(textureSize(heights, 0));
    vec2 uv = (xz / 1000.0 + 0.5) * (n - 1.0) / n + 0.5 / n; // 1000 = kGroundScale
    return textureLod(heights, uv, 0.0).r;
}

#endif // GROUND_HEIGHT_GLSL
