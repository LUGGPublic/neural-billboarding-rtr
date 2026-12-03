#ifndef MLP_GLSL
#define MLP_GLSL

// MLP inference with a learned input encoding, the shader side of EncodedMLP (MLP.h).
//
// The MLP path and precision are chosen at compile time. Keep these in sync with the defines of the same names in
// MLP.h: comment out USE_COOP_VECTOR in both for the FP32 path, or pick the same COOP_VECTOR_TYPE in both.
#define USE_COOP_VECTOR
#ifdef USE_COOP_VECTOR
#define COOP_VECTOR_TYPE gl_ComponentTypeFloat16NV
// #define COOP_VECTOR_TYPE gl_ComponentTypeFloatE4M3NV
// #define COOP_VECTOR_TYPE gl_ComponentTypeFloatE5M2NV
#extension GL_NV_cooperative_vector : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif

layout(buffer_reference, scalar) readonly buffer MLPParam
{
#ifdef USE_COOP_VECTOR
    float16_t values[];
#else
    float values[];
#endif
};

layout(buffer_reference, scalar) readonly buffer MLPOffset
{
    uint values[];
};

layout(buffer_reference, scalar) readonly buffer HashTable
{
    float values[];
};

layout(buffer_reference, scalar) readonly buffer HashLevelOffsets
{
    uint values[];
};

// Filled in from the .mlp file by EncodedMLP; the defaults must match NeuralBillboard.cpp
layout(constant_id = 0) const int INPUT_COUNT = 8;
layout(constant_id = 1) const int OUTPUT_COUNT = 4;
layout(constant_id = 2) const int LAYER_COUNT = 4;
layout(constant_id = 3) const int MLP_DIM = 32;
layout(constant_id = 4) const int ENCODING = 0;
layout(constant_id = 5) const int FREQ_ENC_DIM = 10;
layout(constant_id = 6) const int HASH_NUM_LEVELS = 16;
layout(constant_id = 7) const int HASH_FEAT_PER_LEVEL = 2;
layout(constant_id = 8) const int HASH_BASE_RES = 16;
layout(constant_id = 9) const float HASH_PER_LEVEL_SCALE = 1.5;
layout(constant_id = 10) const int PHI_PLANE_RESOLUTION = 512;
layout(constant_id = 11) const int PHI_PLANE_PHI_DIM = 8;
layout(constant_id = 12) const int PHI_PLANE_FEATURE_DIM = 8;

#ifdef USE_COOP_VECTOR
struct MLP {
    uvec2 params;
    uvec2 weightOffsets;
    uvec2 biasOffsets;
    uvec2 hashTable;
    uvec2 hashLevelOffsets;
};
#else
struct MLP {
    uvec2 weights;
    uvec2 biases;
};
#endif

// Latent texture (phi plane) of encodings 4 and 5: features 0-3 and 4-7, with phi as the third coordinate
layout(set = 2, binding = 1) uniform sampler3D phiPlane[2];

/* Latent texture (phi plane), shared by the cooperative vector and the FP32 paths */

vec3 convert_phi_plane_uv(vec3 p, float mipmap)
{
    // Training samples the plane with align_corners=True, where 0 and 1 are the centres of the first and last
    // texels. Texture coordinates put 0 and 1 on the outer edges instead, so move them in by half a texel.
    vec3 size = vec3(textureSize(phiPlane[0], int(mipmap)));
    vec3 uvp = p * ((size - 1) / size) + 0.5 / size;
    return uvp;
}

float phi_plane_angle(in float inputs[8])
{
    // Azimuth of the view direction (inputs 2-3). With a single slice (the foliage models, whose inputs 2-3 are the
    // light) phi is not used, and is not computed so that a zero vector is never normalized.
    float phi = 0.0;
    if (PHI_PLANE_PHI_DIM > 1) {
        vec2 view = (normalize(vec2(inputs[2], inputs[3]) * 2.0 - 1.0)) * 0.5 + 0.5;
        phi = atan(view.y - 0.5, view.x - 0.5) / (2.0 * 3.14159265) + 0.5; // [0, 1]
    }
    return phi;
}

void sample_phi_plane(vec3 uvp, float mipmap, out vec4 f0, out vec4 f1)
{
    vec3 coord = convert_phi_plane_uv(uvp, mipmap);
    if (ENCODING == 5) {
        // Periodic slices: slice k sits at phi = (k + 0.5) / D, the texel centres of plain texture coordinates, and
        // the REPEAT addressing of phi interpolates the last slice with the first where phi wraps
        coord.z = uvp.z;
    }
    f0 = textureLod(phiPlane[0], coord, mipmap);
    f1 = textureLod(phiPlane[1], coord, mipmap);
}

#ifdef USE_COOP_VECTOR

void freq_encoding(f16vec2 uv, out coopvecNV<float16_t, INPUT_COUNT> enc)
{
    const float min_freq = 0.0;
    const float max_freq = FREQ_ENC_DIM - 1.0;

    for (int i = 0; i < FREQ_ENC_DIM; i++) {
        float freq = pow(2.0, i * (max_freq - min_freq) / (FREQ_ENC_DIM - 1));

        // sin(pi f uv) and cos(pi f uv), as FreqEnc in scripts/model.py (Equation 3 in the paper)
        vec2 s = sin(3.14159 * freq * uv);
        vec2 c = cos(3.14159 * freq * uv);
        enc[i + 0 * FREQ_ENC_DIM] = float16_t(s.x);
        enc[i + 1 * FREQ_ENC_DIM] = float16_t(s.y);
        enc[i + 2 * FREQ_ENC_DIM] = float16_t(c.x);
        enc[i + 3 * FREQ_ENC_DIM] = float16_t(c.y);
    }

    enc[0 + 4 * FREQ_ENC_DIM] = float16_t(uv.x);
    enc[1 + 4 * FREQ_ENC_DIM] = float16_t(uv.y);
}

// Hash grid (encoding 2, cooperative vectors only), following tiny-cuda-nn's 2-D grid encoding

// Coherent prime hash
uint hash(uvec2 p)
{
    uint h = p.x * 1u ^ p.y * 2654435761u;
    return h;
}

float hash_grid_scale(uint level)
{
    return exp2(level * log2(HASH_PER_LEVEL_SCALE)) * HASH_BASE_RES - 1.0;
}

uint hash_grid_resolution(float scale)
{
    return uint(ceil(scale) + 1);
}

uint hash_grid_index(uvec2 p, uint levelSize, uint gridResolution)
{
    uint stride = 1;
    uint index = 0;
    for (uint dim = 0; dim < 2 && stride <= levelSize; dim++) {
        index += p[dim] * stride;
        stride *= gridResolution;
    }

    if (stride > levelSize) {
        index = hash(p);
    }

    return index % levelSize;
}

void hash_pos_fract(vec2 uv, float scale, out uvec2 p, out vec2 f)
{
    uv = fma(vec2(scale), uv, vec2(0.5));
    p = uvec2(floor(uv));
    f = uv - p;
}

void hash_encoding(MLP mlp, f16vec2 uv, out coopvecNV<float16_t, INPUT_COUNT> enc)
{
    HashTable hashTable = HashTable(mlp.hashTable);
    HashLevelOffsets hashLevelOffsets = HashLevelOffsets(mlp.hashLevelOffsets);

    for (int l = 0; l < HASH_NUM_LEVELS; l++) {
        uint offset = hashLevelOffsets.values[l] * HASH_FEAT_PER_LEVEL;
        uint hashmapSize = hashLevelOffsets.values[l + 1] - hashLevelOffsets.values[l];

        float scale = hash_grid_scale(l);
        uint res = hash_grid_resolution(scale);

        vec2 p0;
        vec2 f;
        hash_pos_fract(uv, scale, p0, f);

        // Bilinear blend over the 4 corners
        vec2 levelFeat = vec2(0.0);

        for (int cx = 0; cx <= 1; cx++) {
            for (int cy = 0; cy <= 1; cy++) {
                uvec2 p = uvec2(p0 + ivec2(cx, cy));
                uint idx = hash_grid_index(p, hashmapSize, res);

                vec2 feat = vec2(hashTable.values[offset + idx * HASH_FEAT_PER_LEVEL + 0],
                                 hashTable.values[offset + idx * HASH_FEAT_PER_LEVEL + 1]);

                // Compute weight
                float wx = (cx == 1) ? f.x : (1.0 - f.x);
                float wy = (cy == 1) ? f.y : (1.0 - f.y);
                float w = wx * wy;

                levelFeat.x += feat.x * w;
                levelFeat.y += feat.y * w;
            }
        }
        enc[0 + HASH_FEAT_PER_LEVEL * l] = float16_t(levelFeat.x);
        enc[1 + HASH_FEAT_PER_LEVEL * l] = float16_t(levelFeat.y);
    }
}

void phi_plane_encoding(vec3 uvp, float mipmap, out coopvecNV<float16_t, INPUT_COUNT> enc)
{
    vec4 f0, f1;
    sample_phi_plane(uvp, mipmap, f0, f1);
    enc[0] = float16_t(f0[0]);
    enc[1] = float16_t(f0[1]);
    enc[2] = float16_t(f0[2]);
    enc[3] = float16_t(f0[3]);
    enc[4] = float16_t(f1[0]);
    enc[5] = float16_t(f1[1]);
    enc[6] = float16_t(f1[2]);
    enc[7] = float16_t(f1[3]);
}

void mlp_forward(MLP mlp, in float inputs[8], out float outputs[4])
{
    MLPParam params = MLPParam(mlp.params);
    MLPOffset weightOffsets = MLPOffset(mlp.weightOffsets);
    MLPOffset biasOffsets = MLPOffset(mlp.biasOffsets);

    coopvecNV<float16_t, INPUT_COUNT> input_vec;
    coopvecNV<float16_t, MLP_DIM> mlp_vec;
    coopvecNV<float16_t, OUTPUT_COUNT> output_vec;

    f16vec2 uv = f16vec2(float16_t(inputs[0]), float16_t(inputs[1]));
    if (ENCODING == 0) {
        input_vec[0] = float16_t(inputs[0]);
        input_vec[1] = float16_t(inputs[1]);
        input_vec[2] = float16_t(inputs[2]);
        input_vec[3] = float16_t(inputs[3]);
        input_vec[4] = float16_t(inputs[4]);
        input_vec[5] = float16_t(inputs[5]);
        input_vec[6] = float16_t(inputs[6]);
        input_vec[7] = float16_t(inputs[7]);
    } else if (ENCODING == 1) {
        freq_encoding(uv, input_vec);
        input_vec[2 + 4 * FREQ_ENC_DIM] = float16_t(inputs[2]);
        input_vec[3 + 4 * FREQ_ENC_DIM] = float16_t(inputs[3]);
        input_vec[4 + 4 * FREQ_ENC_DIM] = float16_t(inputs[4]);
        input_vec[5 + 4 * FREQ_ENC_DIM] = float16_t(inputs[5]);
        input_vec[6 + 4 * FREQ_ENC_DIM] = float16_t(inputs[6]);
        input_vec[7 + 4 * FREQ_ENC_DIM] = float16_t(inputs[7]);
    } else if (ENCODING == 2) {
        hash_encoding(mlp, uv, input_vec);
        input_vec[0 + HASH_FEAT_PER_LEVEL * HASH_NUM_LEVELS] = float16_t(inputs[2]);
        input_vec[1 + HASH_FEAT_PER_LEVEL * HASH_NUM_LEVELS] = float16_t(inputs[3]);
        input_vec[2 + HASH_FEAT_PER_LEVEL * HASH_NUM_LEVELS] = float16_t(inputs[4]);
        input_vec[3 + HASH_FEAT_PER_LEVEL * HASH_NUM_LEVELS] = float16_t(inputs[5]);
        input_vec[4 + HASH_FEAT_PER_LEVEL * HASH_NUM_LEVELS] = float16_t(inputs[6]);
        input_vec[5 + HASH_FEAT_PER_LEVEL * HASH_NUM_LEVELS] = float16_t(inputs[7]);
    } else if (ENCODING == 4 || ENCODING == 5) {
        vec3 uvp = vec3(inputs[0], inputs[1], phi_plane_angle(inputs));
        phi_plane_encoding(uvp, 0.0, input_vec);
        input_vec[0 + PHI_PLANE_FEATURE_DIM] = float16_t(inputs[2]);
        input_vec[1 + PHI_PLANE_FEATURE_DIM] = float16_t(inputs[3]);
        input_vec[2 + PHI_PLANE_FEATURE_DIM] = float16_t(inputs[4]);
        input_vec[3 + PHI_PLANE_FEATURE_DIM] = float16_t(inputs[5]);
        input_vec[4 + PHI_PLANE_FEATURE_DIM] = float16_t(inputs[6]);
        input_vec[5 + PHI_PLANE_FEATURE_DIM] = float16_t(inputs[7]);
    }

    /* Input layer */
    coopVecMatMulAddNV(mlp_vec, input_vec, COOP_VECTOR_TYPE, params.values, weightOffsets.values[0], COOP_VECTOR_TYPE,
                       params.values, biasOffsets.values[0], gl_ComponentTypeFloat16NV, MLP_DIM, INPUT_COUNT,
                       gl_CooperativeVectorMatrixLayoutInferencingOptimalNV, false, 0);

    /* ReLU activation */
    mlp_vec = max(coopvecNV<float16_t, MLP_DIM>(float16_t(0)), mlp_vec);

    /* Hidden layers */
    for (int i = 1; i < LAYER_COUNT - 1; i++) {
        coopVecMatMulAddNV(mlp_vec, mlp_vec, COOP_VECTOR_TYPE, params.values, weightOffsets.values[i], COOP_VECTOR_TYPE,
                           params.values, biasOffsets.values[i], gl_ComponentTypeFloat16NV, MLP_DIM, MLP_DIM,
                           gl_CooperativeVectorMatrixLayoutInferencingOptimalNV, false, 0);

        /* ReLU activation */
        mlp_vec = max(coopvecNV<float16_t, MLP_DIM>(float16_t(0)), mlp_vec);
    }

    /* Output layer */
    coopVecMatMulAddNV(output_vec, mlp_vec, COOP_VECTOR_TYPE, params.values, weightOffsets.values[LAYER_COUNT - 1],
                       COOP_VECTOR_TYPE, params.values, biasOffsets.values[LAYER_COUNT - 1], gl_ComponentTypeFloat16NV,
                       OUTPUT_COUNT, MLP_DIM, gl_CooperativeVectorMatrixLayoutInferencingOptimalNV, false, 0);

    /* The output activation is applied by the fragment shader */

    /* Set output */
    outputs[0] = float(output_vec[0]);
    outputs[1] = float(output_vec[1]);
    outputs[2] = float(output_vec[2]);
    outputs[3] = float(output_vec[3]);
}

#else

/* FP32 path. The input and hidden widths must be at most 64. */

void freq_encoding(vec2 uv, out float enc[64])
{
    const float min_freq = 0.0;
    const float max_freq = FREQ_ENC_DIM - 1.0;
    const int num_freq = FREQ_ENC_DIM;

    for (int i = 0; i < num_freq; i++) {
        float freq = pow(2.0, i * (max_freq - min_freq) / (num_freq - 1));

        // sin(pi f uv) and cos(pi f uv), as FreqEnc in scripts/model.py (Equation 3 in the paper)
        vec2 s = sin(3.14159 * freq * uv);
        vec2 c = cos(3.14159 * freq * uv);
        enc[i + 0 * num_freq] = s.x;
        enc[i + 1 * num_freq] = s.y;
        enc[i + 2 * num_freq] = c.x;
        enc[i + 3 * num_freq] = c.y;
    }

    enc[0 + 4 * num_freq] = uv.x;
    enc[1 + 4 * num_freq] = uv.y;
}

void mlp_forward(MLP mlp, in float inputs[8], out float outputs[4])
{
    MLPParam mlp_weights = MLPParam(mlp.weights);
    MLPParam mlp_biases = MLPParam(mlp.biases);

    /* Temporary buffers for propagating through network */
    float z0[64];
    float z1[64];

    for (int i = 0; i < 64; i++) {
        z0[i] = 0.0;
        z1[i] = 0.0;
    }

    if (ENCODING == 0) {
        z0[0] = inputs[0];
        z0[1] = inputs[1];
        z0[2] = inputs[2];
        z0[3] = inputs[3];
        z0[4] = inputs[4];
        z0[5] = inputs[5];
        z0[6] = inputs[6];
        z0[7] = inputs[7];
    } else if (ENCODING == 1) {
        vec2 uv = vec2(inputs[0], inputs[1]);
        freq_encoding(uv, z0);
        z0[2 + 4 * FREQ_ENC_DIM] = inputs[2];
        z0[3 + 4 * FREQ_ENC_DIM] = inputs[3];
        z0[4 + 4 * FREQ_ENC_DIM] = inputs[4];
        z0[5 + 4 * FREQ_ENC_DIM] = inputs[5];
        z0[6 + 4 * FREQ_ENC_DIM] = inputs[6];
        z0[7 + 4 * FREQ_ENC_DIM] = inputs[7];
    } else if (ENCODING == 4 || ENCODING == 5) {
        vec4 f0, f1;
        sample_phi_plane(vec3(inputs[0], inputs[1], phi_plane_angle(inputs)), 0.0, f0, f1);
        z0[0] = f0[0];
        z0[1] = f0[1];
        z0[2] = f0[2];
        z0[3] = f0[3];
        z0[4] = f1[0];
        z0[5] = f1[1];
        z0[6] = f1[2];
        z0[7] = f1[3];
        z0[0 + PHI_PLANE_FEATURE_DIM] = inputs[2];
        z0[1 + PHI_PLANE_FEATURE_DIM] = inputs[3];
        z0[2 + PHI_PLANE_FEATURE_DIM] = inputs[4];
        z0[3 + PHI_PLANE_FEATURE_DIM] = inputs[5];
        z0[4 + PHI_PLANE_FEATURE_DIM] = inputs[6];
        z0[5 + PHI_PLANE_FEATURE_DIM] = inputs[7];
    }

    uint w_offset = 0;
    uint b_offset = 0;

    /* Layer 0 */
    for (int o = 0; o < MLP_DIM; o++) {
        float zt = 0.0;
        for (int i = 0; i < INPUT_COUNT; i++) {
            /* sum(W * A) */
            zt += mlp_weights.values[w_offset + i] * z0[i];
        }

        w_offset += INPUT_COUNT;

        /* Z = sum(W * A) + B */
        zt += mlp_biases.values[b_offset + o];

        /* ReLU */
        z1[o] = max(zt, 0.0);
    }

    b_offset += MLP_DIM;

    /* Hidden layers (LAYER_COUNT includes the input and output layers); activations alternate between z0 and z1 */
    bool latestInZ1 = true;
    for (int l = 1; l < LAYER_COUNT - 1; l++) {
        for (int o = 0; o < MLP_DIM; o++) {
            float zt = 0.0;
            for (int i = 0; i < MLP_DIM; i++) {
                /* sum(W * A) */
                zt += mlp_weights.values[w_offset + i] * (latestInZ1 ? z1[i] : z0[i]);
            }

            w_offset += MLP_DIM;

            /* Z = sum(W * A) + B, ReLU */
            zt = max(zt + mlp_biases.values[b_offset + o], 0.0);
            if (latestInZ1) {
                z0[o] = zt;
            } else {
                z1[o] = zt;
            }
        }

        b_offset += MLP_DIM;
        latestInZ1 = !latestInZ1;
    }

    /* Output layer */
    for (int o = 0; o < OUTPUT_COUNT; o++) {
        float zt = 0.0;
        for (int i = 0; i < MLP_DIM; i++) {
            /* sum(W * A) */
            zt += mlp_weights.values[w_offset + i] * (latestInZ1 ? z1[i] : z0[i]);
        }

        w_offset += MLP_DIM;

        /* Z = sum(W * A) + B */
        zt += mlp_biases.values[b_offset + o];

        /* The output activation is applied by the fragment shader */
        outputs[o] = zt;
    }
}

#endif

#endif
