#include "Mandrill.h"

#include "CloudBillboard.h"
#include "MLP.h"
#include "SkyAtmosphere.h"
#include "TreeBillboard.h"
#include "Vertex.h"

#include "glm/gtx/norm.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <tuple>

// Folder of the downloaded resources (terrain, environment map, trained models), set by src/CMakeLists.txt
#ifndef RES_DIR
#define RES_DIR "res"
#endif

using namespace Mandrill;

class NeuralBillboarding : public App
{
public:
    // Must match the push constants of BillboardCloud.frag and BillboardTree.frag
    struct PushConstant {
        glm::vec3 lightDirection;
        int addResidual;                  // Tree model only
        glm::vec3 ambientColorMultiplier; // Tree: the fitted ambient coefficient. Cloud: the ambient light added.
        int renderMode;
        glm::vec3 lightColor; // Multiplies the output, which is linear in the light. White unless lit by the sky.
        int wireframe;        // Draw the wireframe of the quad over the billboard
    };

    // Must match the push constant of Ground.frag
    struct PushConstantGround {
        glm::vec3 sunDirection;
        int _padding0;
        glm::vec3 sunColor;
        int _padding1;
        glm::vec3 ambientColor;
        int _padding2;
    };

    // Must match the push constants of Arrow.frag and Environment.frag
    struct PushConstantMisc {
        glm::vec3 color; // Arrow colour
        int _padding0;
        glm::vec2 viewport;
        int _padding1;
        int _padding2;
    };

    // One frame of a performance run. Times of a kind of billboard that is not in the scene are NaN.
    struct PerformanceSample {
        uint32_t frame;
        float angle;            // Position on the camera track, [0, 1)
        double cpuFrameTime;    // ms between the starts of two frames, the frame rate seen by the user
        float gpuFrameTime;     // ms
        float treeTime;         // ms
        uint64_t treeFragments; // Fragment shader invocations of the trees
        float cloudTime;        // ms
        uint64_t cloudFragments;
    };

    // What a frame in flight recorded into its queries, read back once its fence has been waited for
    struct FrameQueries {
        bool recorded = false;
        bool trees = false;
        bool clouds = false;
        bool sampled = false; // Part of a performance run
        uint32_t frame = 0;
        float angle = 0.0f;
        double cpuFrameTime = 0.0;
    };

    enum {
        PIPELINE_ENVMAP,
        PIPELINE_GROUND,
        PIPELINE_ARROW,
        PIPELINE_COUNT,
    };

    enum {
        TIMESTAMP_CLOUD_BEGIN,
        TIMESTAMP_CLOUD_END,
        TIMESTAMP_TREE_BEGIN,
        TIMESTAMP_TREE_END,
        TIMESTAMP_FRAME_BEGIN,
        TIMESTAMP_FRAME_END,
        TIMESTAMP_COUNT,
    };

    enum {
        STATISTICS_TREE,
        STATISTICS_CLOUD,
        STATISTICS_COUNT,
    };

    // Frames rendered from the start of the track before sampling, so that clocks and caches settle
    static constexpr uint32_t kPerformanceWarmupFrames = 300;

    // Where Save view and Load view keep the camera and the light, in the working directory
    static constexpr const char* kViewFile = "view.txt";

    // The ground mesh spans [-0.5, 0.5]^2 and is drawn this many times larger. Also hard-coded in Ground.frag and
    // GroundHeight.glsl.
    static constexpr float kGroundScale = 1000.0f;

    // Vertical field of view of the camera, in degrees
    static constexpr float kCameraFov = 60.0f;

    // Texels across the mask of the trees' shadows, about a metre each
    static constexpr uint32_t kTreeShadowMaskSize = 1024;

    // Trees are placed within this radius of the origin, inside the ground
    static constexpr float kTreeAreaRadius = 450.0f;

    // Tree and cloud counts of the scene loaded at startup
    static constexpr int kDefaultTreeCount = 300;
    static constexpr int kDefaultCloudCount = 20;

    static float random(bool reset = false)
    {
        static std::random_device dev;
        static std::mt19937 rng(dev());
        static std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        if (reset) {
            rng.seed();
        }
        return dis(rng);
    }

    glm::vec2 randomInDisc(float radius)
    {
        float r = radius * sqrt(random());
        float t = random() * 2.0f * static_cast<float>(M_PI);
        glm::vec2 pos = glm::vec2(r * cosf(t), r * sinf(t));
        return pos;
    }

    void createQuad()
    {
        std::vector<BillboardVertex::Vertex> vertices;
        std::vector<uint32_t> indices;

        vertices.push_back({{-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f}});
        vertices.push_back({{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f}});
        vertices.push_back({{-1.0f, 2.0f, 0.0f}, {0.0f, 1.0f}});
        vertices.push_back({{1.0f, 2.0f, 0.0f}, {1.0f, 1.0f}});

        indices = {0, 1, 3, 0, 3, 2};

        size_t verticesSize = vertices.size() * sizeof(vertices[0]);
        size_t indicesSize = indices.size() * sizeof(indices[0]);

        mpQuadVertexBuffer =
            mpDevice->createBuffer(verticesSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mpQuadIndexBuffer =
            mpDevice->createBuffer(indicesSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        mpQuadVertexBuffer->copyFromHost(vertices.data(), verticesSize);
        mpQuadIndexBuffer->copyFromHost(indices.data(), indicesSize);

        mQuadIndexCount = count(indices);
    }

    void drawQuad(VkCommandBuffer cmd)
    {
        // Bind vertices
        std::array<VkBuffer, 1> vertexBuffers = {mpQuadVertexBuffer->getBuffer()};
        std::array<VkDeviceSize, 1> offsets = {0};
        vkCmdBindVertexBuffers(cmd, 0, count(vertexBuffers), vertexBuffers.data(), offsets.data());
        vkCmdBindIndexBuffer(cmd, mpQuadIndexBuffer->getBuffer(), 0, VK_INDEX_TYPE_UINT32);

        // Draw mesh
        vkCmdDrawIndexed(cmd, mQuadIndexCount, 1, 0, 0, 0);
    }

    void createArrow()
    {
        std::vector<BillboardVertex::Vertex> vertices;
        std::vector<uint32_t> indices;

        // Arrow does not have proper texture coordinates
        const float t = 0.1f;
        vertices.push_back({{0.0f, -t, -t}, {0.0f, 0.0f}});
        vertices.push_back({{0.0f, -t, t}, {0.0f, 0.0f}});
        vertices.push_back({{0.0f, t, t}, {0.0f, 0.0f}});
        vertices.push_back({{0.0f, t, -t}, {0.0f, 0.0f}});
        vertices.push_back({{1.0f, -t, -t}, {0.0f, 0.0f}});
        vertices.push_back({{1.0f, -t, t}, {0.0f, 0.0f}});
        vertices.push_back({{1.0f, t, t}, {0.0f, 0.0f}});
        vertices.push_back({{1.0f, t, -t}, {0.0f, 0.0f}});
        vertices.push_back({{1.0f, -2.0f * t, -2.0f * t}, {1.0f, 0.0f}});
        vertices.push_back({{1.0f, -2.0f * t, 2.0f * t}, {1.0f, 0.0f}});
        vertices.push_back({{1.0f, 2.0f * t, 2.0f * t}, {1.0f, 0.0f}});
        vertices.push_back({{1.0f, 2.0f * t, -2.0f * t}, {1.0f, 0.0f}});
        vertices.push_back({{1.0f + 4.0f * t, 0.0f, 0.0f}, {1.0f, 1.0f}});

        indices = {
            0, 1, 2, 0, 2, 3, 4, 0, 3,  4, 3,  7,  0,  4, 5,  0, 5,  1, 1, 5,  6,  1,  6,  2,
            2, 6, 7, 2, 7, 3, 8, 9, 10, 8, 10, 11, 12, 8, 11, 8, 12, 9, 9, 12, 10, 10, 12, 11,
        };

        size_t verticesSize = vertices.size() * sizeof(vertices[0]);
        size_t indicesSize = indices.size() * sizeof(indices[0]);

        mpArrowVertexBuffer =
            mpDevice->createBuffer(verticesSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mpArrowIndexBuffer =
            mpDevice->createBuffer(indicesSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        mpArrowVertexBuffer->copyFromHost(vertices.data(), verticesSize);
        mpArrowIndexBuffer->copyFromHost(indices.data(), indicesSize);

        mArrowIndexCount = count(indices);
    }

    void drawArrow(VkCommandBuffer cmd)
    {
        // Bind vertices
        std::array<VkBuffer, 1> vertexBuffers = {mpArrowVertexBuffer->getBuffer()};
        std::array<VkDeviceSize, 1> offsets = {0};
        vkCmdBindVertexBuffers(cmd, 0, count(vertexBuffers), vertexBuffers.data(), offsets.data());
        vkCmdBindIndexBuffer(cmd, mpArrowIndexBuffer->getBuffer(), 0, VK_INDEX_TYPE_UINT32);

        // Draw mesh
        vkCmdDrawIndexed(cmd, mArrowIndexCount, 1, 0, 0, 0);
    }

    // Top-down mask of the fraction of sunlight that reaches the ground under the trees, read by Ground.frag. Each tree
    // is one soft disc between its trunk and the shadow of the middle of its crown, splatted on the CPU. Rebuilt only
    // when the trees, the light or the strength change; the rebuild waits for the GPU.
    void updateTreeShadowMask()
    {
        bool enabled = mRenderGround && mRenderTreeShadows && !mTreeBillboards.empty();
        auto key =
            std::make_tuple(enabled, mLightDirection.x, mLightDirection.y, mLightDirection.z, mTreeShadowStrength,
                            mTreeTransforms.size(), mTreeBillboards.size(), mTreeLayoutGeneration);
        if (mpTreeShadowMask && key == mTreeShadowKey) {
            return;
        }
        mTreeShadowKey = key;

        const uint32_t n = enabled ? kTreeShadowMaskSize : 1;
        std::vector<float> lit(static_cast<size_t>(n) * n, 1.0f);
        if (enabled) {
            const glm::vec3 L = glm::normalize(mLightDirection);
            const float texel = kGroundScale / static_cast<float>(n);
            for (const auto& m : mTreeTransforms) {
                glm::vec2 base = glm::vec2(m[3].x, m[3].z);
                float size = m[0][0]; // The billboard spans [-size, size] across and 2 size up

                // Shadow of the middle of the crown, about 1.2 sizes up. A low sun would cast it far away, so it is
                // kept within a crown's width of the trunk.
                glm::vec2 shift = glm::vec2(L.x, L.z) / std::max(-L.y, 0.2f) * 1.2f * size;
                float shiftLength = glm::length(shift);
                if (shiftLength > 1.5f * size) {
                    shift *= 1.5f * size / shiftLength;
                }
                glm::vec2 centre = base + 0.5f * shift;
                float radius = 0.8f * size + 0.25f * glm::length(shift);

                auto texelRange = [&](float c) {
                    int lo = static_cast<int>(std::floor((c - radius + 0.5f * kGroundScale) / texel));
                    int hi = static_cast<int>(std::ceil((c + radius + 0.5f * kGroundScale) / texel));
                    return std::make_pair(std::max(lo, 0), std::min(hi, static_cast<int>(n) - 1));
                };
                auto [i0, i1] = texelRange(centre.x);
                auto [j0, j1] = texelRange(centre.y);
                for (int j = j0; j <= j1; j++) {
                    for (int i = i0; i <= i1; i++) {
                        glm::vec2 p = (glm::vec2(i, j) + 0.5f) * texel - 0.5f * kGroundScale;
                        float r = glm::length(p - centre) / radius;
                        if (r >= 1.0f) {
                            continue;
                        }
                        // Darkest in the middle, fading out towards the rim; overlapping crowns shade more
                        float shadow = mTreeShadowStrength * (1.0f - glm::smoothstep(0.2f, 1.0f, r));
                        lit[static_cast<size_t>(j) * n + i] *= 1.0f - shadow;
                    }
                }
            }
        }

        vkDeviceWaitIdle(mpDevice->getDevice());
        mpTreeShadowMask = mpDevice->createTextureFromBuffer(TextureType::Texture2D, VK_FORMAT_R32_SFLOAT, lit.data(),
                                                             n, n, 1, sizeof(float));
        mpTreeShadowMask->setAddressMode(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        mPipelines[PIPELINE_GROUND]->getShader()->setResource("treeShadow", mpTreeShadowMask);
    }

    // Ground height in world units at each vertex of the ground mesh, a regular grid over [-0.5, 0.5]^2 drawn scaled by
    // kGroundScale. The trees and their shadows are placed on it.
    ptr<Texture> createGroundHeightTexture(const std::filesystem::path& objPath)
    {
        std::vector<glm::vec3> vertices;
        std::ifstream file(objPath);
        std::string line;
        while (std::getline(file, line)) {
            if (line.rfind("v ", 0) == 0) {
                glm::vec3 v;
                std::istringstream(line.substr(2)) >> v.x >> v.y >> v.z;
                vertices.push_back(v);
            }
        }

        uint32_t n = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vertices.size()))));
        if (n < 2 || n * n != vertices.size()) {
            Log::Error("The ground mesh {} is not a square grid ({} vertices), the trees will stand at height 0",
                       objPath.string(), vertices.size());
            n = 2;
        }

        std::vector<float>& heights = mGroundHeights;
        heights.assign(static_cast<size_t>(n) * n, 0.0f);
        mGroundGridSize = n;
        if (n * n == vertices.size()) {
            for (const auto& v : vertices) {
                auto index = [n](float coord) {
                    long i = std::lround((coord + 0.5f) * static_cast<float>(n - 1));
                    return static_cast<uint32_t>(std::clamp(i, 0L, static_cast<long>(n - 1)));
                };
                heights[static_cast<size_t>(index(v.z)) * n + index(v.x)] = v.y * kGroundScale;
            }
        }

        auto pTexture = mpDevice->createTextureFromBuffer(TextureType::Texture2D, VK_FORMAT_R32_SFLOAT, heights.data(),
                                                          n, n, 1, sizeof(float));
        pTexture->setAddressMode(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                 VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        return pTexture;
    }

    // Height of the ground under a point, as GroundHeight.glsl looks it up for the trees
    float groundHeightAt(float x, float z) const
    {
        if (mGroundHeights.empty()) {
            return 0.0f;
        }
        const float n = static_cast<float>(mGroundGridSize);
        auto coord = [n](float c) { return std::clamp((c / kGroundScale + 0.5f) * (n - 1.0f), 0.0f, n - 1.0f); };
        float u = coord(x), v = coord(z);
        uint32_t i0 = static_cast<uint32_t>(u), j0 = static_cast<uint32_t>(v);
        uint32_t i1 = std::min(i0 + 1, mGroundGridSize - 1), j1 = std::min(j0 + 1, mGroundGridSize - 1);
        float fu = u - static_cast<float>(i0), fv = v - static_cast<float>(j0);
        auto h = [&](uint32_t i, uint32_t j) { return mGroundHeights[static_cast<size_t>(j) * mGroundGridSize + i]; };
        return glm::mix(glm::mix(h(i0, j0), h(i1, j0), fu), glm::mix(h(i0, j1), h(i1, j1), fu), fv);
    }

    // Puts the camera in front of a billboard, looking along -x, at the distance where the billboard just fills the
    // frame
    void lookAtBillboard(const glm::mat4& transform, bool tree)
    {
        float halfWidth = transform[0][0];
        float halfHeight = transform[1][1]; // The quad spans 2 halfHeight up from its origin
        glm::vec3 origin = glm::vec3(transform[3]);
        if (tree) {
            origin.y +=
                groundHeightAt(origin.x, origin.z); // Trees stand on the ground, as BillboardTree.vert puts them
        }
        glm::vec3 centre = origin + glm::vec3(0.0f, halfHeight, 0.0f);

        float tanHalf = std::tan(glm::radians(kCameraFov) * 0.5f);
        float distance = 1.1f * std::max(halfHeight / tanHalf, halfWidth / (tanHalf * mpSwapchain->getAspectRatio()));

        mCameraTrackAnimation = 2.0f; // Stop the track, which would move the camera
        mpCamera->setFov(kCameraFov);
        mpCamera->setPosition(centre + glm::vec3(distance, 0.0f, 0.0f));
        mpCamera->setTarget(centre);
    }

    void loadGround()
    {
        const std::filesystem::path folder = std::filesystem::path(RES_DIR) / "terrain";
        const std::filesystem::path objPath = folder / "terrain.obj";
        const std::vector<std::pair<std::string, std::string>> textures = {
            {"forestLeavesDiff", "forest_leaves_02_diff.jpg"},
            {"forestLeavesNorm", "forest_leaves_02_nor_gl.jpg"},
            {"brownMudDiff", "brown_mud_leaves_01_diff.jpg"},
            {"brownMudNorm", "brown_mud_leaves_01_nor_gl.jpg"},
            {"brownMudMask", "brown_mud_mask.jpg"},
            {"lichenRockDiff", "lichen_rock_diff.jpg"},
            {"lichenRockNorm", "lichen_rock_nor_gl.jpg"},
            {"lichenRockMask", "lichen_rock_mask.jpg"},
        };

        mGroundAvailable = std::filesystem::exists(objPath);
        for (const auto& [name, file] : textures) {
            mGroundAvailable = mGroundAvailable && std::filesystem::exists(folder / "textures" / file);
        }
        if (!mGroundAvailable) {
            Log::Warning("The terrain was not found in {}, the ground is not drawn and the trees stand at height 0. "
                         "Configure the project with CMake to download the resources.",
                         folder.string());
            float height = 0.0f;
            mpTextureHeightMap = mpDevice->createTextureFromBuffer(TextureType::Texture2D, VK_FORMAT_R32_SFLOAT,
                                                                   &height, 1, 1, 1, sizeof(float));
            return;
        }

        mpGroundScene = mpDevice->createScene();
        auto meshIndices = mpGroundScene->addMeshFromFile(objPath);
        mGroundNodeIdx = mpGroundScene->addNode();
        auto& node = mpGroundScene->getNode(mGroundNodeIdx);
        for (auto meshIndex : meshIndices) {
            node.addMesh(meshIndex);
        }
        mpGroundScene->compile();
        mpGroundScene->syncToDevice();

        mpTextureHeightMap = createGroundHeightTexture(objPath);

        bool useMipmaps = true;
        auto pShader = mPipelines[PIPELINE_GROUND]->getShader();
        for (const auto& [name, file] : textures) {
            auto pTexture = mpDevice->createTextureFromFile(TextureType::Texture2D, VK_FORMAT_R8G8B8A8_UNORM,
                                                            folder / "textures" / file, useMipmaps);
            pShader->setResource(name, pTexture);
            mGroundTextures.push_back(pTexture);
        }
    }

    // Where a model's matrix lives for a given frame in flight. Every model holds one copy per frame, laid out
    // with the fastest varying index last.
    uint32_t modelMatrixIndex(uint32_t model, uint32_t frameInFlightIndex) const
    {
        return model * mpDevice->getFramesInFlightCount() + frameInFlightIndex;
    }

    // Model matrices: Ground (1) + Arrow (4) + Clouds + Trees. Grows the buffer if needed and marks the matrices for
    // upload in uploadModelMatrices().
    void updateUniforms()
    {
        uint32_t modelCount = mModelUniformOffset + count(mCloudTransforms) + count(mTreeTransforms);
        uint32_t required = modelCount * mpDevice->getFramesInFlightCount();

        if (!mpModelUniform || mpModelUniform->getElementCount() < required) {
            uint32_t capacity = mpModelUniform ? std::max(required, 2 * mpModelUniform->getElementCount()) : required;
            mpModelUniform = mpDevice->createDynamicBuffer(sizeof(glm::mat4), capacity);
            attachSharedResources();
        }

        mModelUniformDirtyFrames = mpDevice->getFramesInFlightCount();
    }

    void uploadModelMatrices()
    {
        if (mModelUniformDirtyFrames == 0) {
            return;
        }
        mModelUniformDirtyFrames--;

        uint32_t frame = mpDevice->getFrameInFlightIndex();

        // Ground
        glm::mat4 groundTransform = glm::scale(glm::mat4(1.0f), glm::vec3(kGroundScale));
        mpModelUniform->copyFromHost(&groundTransform, modelMatrixIndex(0, frame));

        // Light vector arrow
        glm::mat4 arrowTransform = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 10.0f, 0.0f));
        arrowTransform = glm::rotate(arrowTransform, mLightPhi, glm::vec3(0.0f, 1.0f, 0.0f));
        arrowTransform = glm::rotate(arrowTransform, mLightTheta, glm::vec3(1.0f, 0.0f, 0.0f));
        arrowTransform = glm::rotate(arrowTransform, glm::radians(90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
        mpModelUniform->copyFromHost(&arrowTransform, modelMatrixIndex(1, frame));

        // Base vector arrows
        glm::mat4 base = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.1f, 0.0f));
        glm::mat4 baseY = glm::rotate(base, glm::radians(90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
        glm::mat4 baseZ = glm::rotate(base, glm::radians(-90.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        mpModelUniform->copyFromHost(&base, modelMatrixIndex(2, frame));
        mpModelUniform->copyFromHost(&baseY, modelMatrixIndex(3, frame));
        mpModelUniform->copyFromHost(&baseZ, modelMatrixIndex(4, frame));

        // Cloud
        uint32_t i = mModelUniformOffset;
        for (auto& mat : mCloudTransforms) {
            mpModelUniform->copyFromHost(&mat, modelMatrixIndex(i, frame));
            i++;
        }

        // Trees
        i = mModelUniformOffset + count(mCloudTransforms);
        for (auto& mat : mTreeTransforms) {
            mpModelUniform->copyFromHost(&mat, modelMatrixIndex(i, frame));
            i++;
        }
    }

    // Mitchell's best-candidate sampling in a disc: each point is the candidate farthest from the points placed so
    // far, out of a few uniform candidates
    std::vector<glm::vec2> bestCandidateInDisc(float radius, uint32_t pointCount, uint32_t candidates = 16)
    {
        std::vector<glm::vec2> points;
        points.reserve(pointCount);
        for (uint32_t i = 0; i < pointCount; i++) {
            glm::vec2 best = randomInDisc(radius);
            float bestDistance = -1.0f;
            for (uint32_t c = 0; c < candidates && !points.empty(); c++) {
                glm::vec2 candidate = c == 0 ? best : randomInDisc(radius);
                float distance = std::numeric_limits<float>::max();
                for (const auto& p : points) {
                    distance = std::min(distance, glm::length2(candidate - p));
                }
                if (distance > bestDistance) {
                    best = candidate;
                    bestDistance = distance;
                }
            }
            points.push_back(best);
        }
        return points;
    }

    // Best-candidate sampling of discs with different radii, maximising the gaps between their edges. The first
    // centres.size() discs are fixed. Gaps wider than the typical spacing count as wide enough, so a uniform grid
    // limits the search to the cells next to a candidate.
    std::vector<glm::vec2> bestCandidateDiscsInDisc(float radius, const std::vector<float>& radii,
                                                    std::vector<glm::vec2> centres, uint32_t candidates = 16)
    {
        size_t fixedCount = centres.size();
        centres.resize(radii.size());
        if (radii.empty()) {
            return centres;
        }

        float rMax = *std::max_element(radii.begin(), radii.end());
        float spacing = radius * sqrtf(static_cast<float>(M_PI) / static_cast<float>(radii.size()));

        // Every disc that can come closer than the spacing to a candidate is in its own cell or the eight around it
        int cells = std::clamp(static_cast<int>(2.0f * radius / (spacing + 2.0f * rMax)), 1, 512);
        float cell = 2.0f * radius / static_cast<float>(cells);
        std::vector<std::vector<uint32_t>> grid(cells * cells);
        auto cellOf = [&](glm::vec2 p) {
            return glm::clamp(glm::ivec2((p + radius) / cell), glm::ivec2(0), glm::ivec2(cells - 1));
        };

        auto gap = [&](glm::vec2 c, float r) {
            float g = spacing;
            glm::ivec2 k = cellOf(c);
            for (int y = std::max(k.y - 1, 0); y <= std::min(k.y + 1, cells - 1); y++) {
                for (int x = std::max(k.x - 1, 0); x <= std::min(k.x + 1, cells - 1); x++) {
                    for (uint32_t j : grid[y * cells + x]) {
                        g = std::min(g, glm::length(c - centres[j]) - r - radii[j]);
                    }
                }
            }
            return g;
        };

        auto insert = [&](size_t i) {
            glm::ivec2 k = cellOf(centres[i]);
            grid[k.y * cells + k.x].push_back(static_cast<uint32_t>(i));
        };

        for (size_t i = 0; i < fixedCount; i++) {
            insert(i);
        }
        for (size_t i = fixedCount; i < radii.size(); i++) {
            glm::vec2 best = randomInDisc(radius);
            float bestGap = gap(best, radii[i]);
            for (uint32_t c = 1; c < candidates && bestGap < spacing; c++) {
                glm::vec2 candidate = randomInDisc(radius);
                float g = gap(candidate, radii[i]);
                if (g > bestGap) {
                    best = candidate;
                    bestGap = g;
                }
            }
            centres[i] = best;
            insert(i);
        }
        return centres;
    }

    void setCloudUniforms()
    {
        // Reset seed
        random(true);

        // A single cloud stays at the origin, to be looked at up close
        if (mCloudTransforms.size() == 1) {
            mCloudTransforms[0] = glm::scale(glm::translate(glm::vec3(0.0f, 30.0f, 0.0f)), glm::vec3(5.0f, 5.0f, 1.0f));
            updateUniforms();
            return;
        }

        auto positions = bestCandidateInDisc(mCloudSpread, count(mCloudTransforms));
        for (size_t i = 0; i < mCloudTransforms.size(); i++) {
            float y = 50.0f + 10.0f * random();
            float s = 10.0f + 25.0f * random();
            glm::mat4 mat = glm::translate(glm::vec3(positions[i].x, y, positions[i].y));
            mCloudTransforms[i] = glm::scale(mat, glm::vec3(s, s, 1.0f));
        }

        updateUniforms();
    }

    void setTreeUniforms()
    {
        mTreeLayoutGeneration++;

        if (mTreeBillboards.empty() || mTreeTransforms.empty()) {
            updateUniforms();
            return;
        }

        // The first tree stands at the origin at the nominal scale of its model, to be looked at up close
        {
            float s = mTreeBillboards[0]->getScale();
            glm::mat4 mat = glm::translate(glm::vec3(0.0f, mTreeBillboards[0]->getOffset(), 0.0f));
            mTreeTransforms[0] = glm::scale(mat, glm::vec3(s, s, 1.0f));
        }

        // Reset seed
        random(true);

        // The sizes are picked first, so that the placement can keep the edges of the trees apart rather than only
        // their centres. A billboard spans [-s, s] sideways, which is taken as the footprint of the tree.
        std::vector<float> scales(mTreeTransforms.size());
        for (size_t i = 0; i < scales.size(); i++) {
            uint32_t m = (i) % count(mTreeBillboards);
            scales[i] = mTreeBillboards[m]->getScale() * (i == 0 ? 1.0f : 1.0f + 0.1f * random());
        }
        auto positions = bestCandidateDiscsInDisc(kTreeAreaRadius, scales, {glm::vec2(0.0f)});

        for (size_t i = 1; i < mTreeTransforms.size(); i++) {
            glm::vec2 xz = positions[i];
            uint32_t m = (i) % count(mTreeBillboards);
            float s = scales[i];
            // The offset is for the tree at its nominal scale, so it grows with the size of this one
            float y = mTreeBillboards[m]->getOffset() * s / mTreeBillboards[m]->getScale();

            glm::mat4 mat = glm::translate(glm::vec3(xz.x, y, xz.y));
            mat = glm::scale(mat, glm::vec3(s, s, 1.0f));
            mTreeTransforms[i] = mat;
        }

        updateUniforms();
    }

    // Every shader the app renders with, so that the shared resources can be attached to all of them at once
    std::vector<ptr<Shader>> getShaders() const
    {
        std::vector<ptr<Shader>> shaders;
        for (auto& pPipeline : mPipelines) {
            if (pPipeline) {
                shaders.push_back(pPipeline->getShader());
            }
        }
        for (auto& bb : mCloudBillboards) {
            shaders.push_back(bb->getShader());
        }
        for (auto& bb : mTreeBillboards) {
            shaders.push_back(bb->getShader());
        }
        return shaders;
    }

    // Attach the resources the shaders have in common: the camera matrices and the model matrices
    void attachSharedResources()
    {
        for (auto& pShader : getShaders()) {
            if (mpCamera && pShader->hasResource("camera")) {
                pShader->setResource("camera", mpCamera->getUniformBuffer());
            }

            if (mpModelUniform && pShader->hasResource("mesh")) {
                // Bound per draw with a dynamic offset, see bindModel()
                pShader->setResource("mesh", mpModelUniform->getBuffer(), 0, mpModelUniform->getElementSize());
            }
        }
    }

    // Bind the camera matrices, which the shader picks this frame's copy of on its own
    void bindCamera(VkCommandBuffer cmd, ptr<Shader> pShader)
    {
        auto info = pShader->getResourceInfo("camera");
        if (info) {
            pShader->bindResources(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, info->set);
        }
    }

    // Bind one model matrix (per model and frame in flight) out of the shared buffer, with a dynamic offset
    void bindModel(VkCommandBuffer cmd, ptr<Shader> pShader, uint32_t index)
    {
        auto info = pShader->getResourceInfo("mesh");
        if (info) {
            uint32_t offset = mpModelUniform->getOffset(modelMatrixIndex(index, mpDevice->getFrameInFlightIndex()));
            pShader->bindResourcesWithOffsets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, info->set, {offset});
        }
    }

    void createQueryPoolTimestamp()
    {
        VkQueryPoolCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = mpDevice->getFramesInFlightCount() * TIMESTAMP_COUNT,
        };
        Check::Vk(vkCreateQueryPool(mpDevice->getDevice(), &ci, nullptr, &mQueryPool));

        // Fragment shader invocations, so that times can be given per shaded fragment
        VkQueryPoolCreateInfo statisticsCi = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
            .queryCount = mpDevice->getFramesInFlightCount() * STATISTICS_COUNT,
            .pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
        };
        Check::Vk(vkCreateQueryPool(mpDevice->getDevice(), &statisticsCi, nullptr, &mStatisticsPool));

        mFrameQueries.resize(mpDevice->getFramesInFlightCount());
    }

    void destroyQueryPoolTimestamp()
    {
        vkDeviceWaitIdle(mpDevice->getDevice());
        vkDestroyQueryPool(mpDevice->getDevice(), mQueryPool, nullptr);
        vkDestroyQueryPool(mpDevice->getDevice(), mStatisticsPool, nullptr);
    }

    // Reads the queries of a frame in flight. Only called once the frame's fence has been waited for, so the results
    // are available and the wait bit never stalls.
    void readQueries(uint32_t inFlightIndex)
    {
        FrameQueries& q = mFrameQueries[inFlightIndex];
        if (!q.recorded) {
            return;
        }
        q.recorded = false;

        auto read = [&](VkQueryPool pool, uint32_t first, uint32_t count, uint64_t* pData) {
            Check::Vk(vkGetQueryPoolResults(mpDevice->getDevice(), pool, first, count, count * sizeof(uint64_t), pData,
                                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        };
        uint32_t ts = TIMESTAMP_COUNT * inFlightIndex;
        uint32_t st = STATISTICS_COUNT * inFlightIndex;
        read(mQueryPool, ts + TIMESTAMP_FRAME_BEGIN, 2, &mTimestamps[TIMESTAMP_FRAME_BEGIN]);
        if (q.trees) {
            read(mQueryPool, ts + TIMESTAMP_TREE_BEGIN, 2, &mTimestamps[TIMESTAMP_TREE_BEGIN]);
            read(mStatisticsPool, st + STATISTICS_TREE, 1, &mFragmentCounts[STATISTICS_TREE]);
        }
        if (q.clouds) {
            read(mQueryPool, ts + TIMESTAMP_CLOUD_BEGIN, 2, &mTimestamps[TIMESTAMP_CLOUD_BEGIN]);
            read(mStatisticsPool, st + STATISTICS_CLOUD, 1, &mFragmentCounts[STATISTICS_CLOUD]);
        }

        if (q.sampled) {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            mPerformanceSamples.push_back({
                .frame = q.frame,
                .angle = q.angle,
                .cpuFrameTime = q.cpuFrameTime,
                .gpuFrameTime = timestampDuration(TIMESTAMP_FRAME_BEGIN, TIMESTAMP_FRAME_END),
                .treeTime = q.trees ? timestampDuration(TIMESTAMP_TREE_BEGIN, TIMESTAMP_TREE_END) : nan,
                .treeFragments = q.trees ? mFragmentCounts[STATISTICS_TREE] : 0,
                .cloudTime = q.clouds ? timestampDuration(TIMESTAMP_CLOUD_BEGIN, TIMESTAMP_CLOUD_END) : nan,
                .cloudFragments = q.clouds ? mFragmentCounts[STATISTICS_CLOUD] : 0,
            });
        }
    }

    // ms between two of the last read timestamps
    float timestampDuration(uint32_t begin, uint32_t end) const
    {
        return static_cast<float>(mTimestamps[end] - mTimestamps[begin]) *
               mpDevice->getProperties().physicalDevice.limits.timestampPeriod * 1e-6f;
    }

    void cameraTrack(ptr<Camera> pCamera, float animation)
    {
        auto track = [](float r, float y, float a) -> glm::vec3 {
            return glm::vec3(r * cosf(2.0f * static_cast<float>(M_PI) * a), y,
                             r * sinf(2.0f * static_cast<float>(M_PI) * a));
        };

        pCamera->setPosition(track(mCameraTrackRadius, mCameraTrackHeight, animation));
        pCamera->setTarget(mCameraTrackTarget);
    }

    // A performance run renders a fixed number of frames at fixed steps around the camera track, independent of the
    // frame rate, so that every configuration is sampled at the same camera positions. It starts with warm-up frames
    // that are not sampled.
    void startPerformanceRun()
    {
        mPerformanceRun = true;
        mPerformanceFrame = 0;
        mPerformanceSamples.clear();
        mpDevice->setVsync(false);
        mpSwapchain->recreate();
        mCameraTrackAnimation = 0.0f;
        cameraTrack(mpCamera, mCameraTrackAnimation);
    }

    void finishPerformanceRun()
    {
        mPerformanceRun = false;
        mCameraTrackAnimation = 2.0f;

        // The last frames are still in flight
        vkDeviceWaitIdle(mpDevice->getDevice());
        for (uint32_t i = 0; i < count(mFrameQueries); i++) {
            readQueries(i);
        }
        std::sort(mPerformanceSamples.begin(), mPerformanceSamples.end(),
                  [](const PerformanceSample& a, const PerformanceSample& b) { return a.frame < b.frame; });

        char timestamp[64];
        time_t t = std::time(nullptr);
        std::strftime(timestamp, 64, "%Y-%m-%d_%H-%M-%S", std::localtime(&t));
        std::filesystem::path filename = std::format("{}_performance.csv", timestamp);
        std::ofstream file(filename);
        writePerformanceHeader(file);
        file << "frame,angle,cpu_frame_ms,gpu_frame_ms,tree_ms,tree_fragments,cloud_ms,cloud_fragments\n";
        for (auto& s : mPerformanceSamples) {
            file << std::format("{},{:.6f},{:.4f},{:.4f},{:.4f},{},{:.4f},{}\n", s.frame, s.angle, s.cpuFrameTime,
                                s.gpuFrameTime, s.treeTime, s.treeFragments, s.cloudTime, s.cloudFragments);
        }
        file.close();
        Log::Info("Performance run written to {}", filename.string());
    }

    // The configuration of a run, as comment lines, so that a result file says what it measured
    void writePerformanceHeader(std::ofstream& file)
    {
        VkPhysicalDeviceDriverProperties driver = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 prop = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver};
        vkGetPhysicalDeviceProperties2(mpDevice->getPhysicalDevice(), &prop);
        uint32_t api = prop.properties.apiVersion;

#ifdef USE_COOP_VECTOR
        std::string mlp = COOP_VECTOR_TYPE == VK_COMPONENT_TYPE_FLOAT16_KHR     ? "cooperative vectors FP16"
                          : COOP_VECTOR_TYPE == VK_COMPONENT_TYPE_FLOAT_E4M3_NV ? "cooperative vectors FP8 E4M3"
                                                                                : "cooperative vectors FP8 E5M2";
#else
        std::string mlp = "GLSL FP32";
#endif

        file << std::format("# device: {}\n", prop.properties.deviceName);
        file << std::format("# driver: {} {}\n", driver.driverName, driver.driverInfo);
        file << std::format("# vulkan: {}.{}.{}\n", VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api),
                            VK_API_VERSION_PATCH(api));
        file << std::format("# resolution: {}x{}, samples: {}\n", mpSwapchain->getExtent().width,
                            mpSwapchain->getExtent().height, static_cast<uint32_t>(mpDevice->getSampleCount()));
        file << std::format("# mlp: {}\n", mlp);
        file << std::format("# trees: {}\n", mTreeBillboards.empty() ? 0 : mTreeTransforms.size());
        for (auto& bb : mTreeBillboards) {
            file << std::format("# tree model: {}\n", bb->getMLP()->getPath().string());
        }
        file << std::format("# clouds: {}, spread: {}\n", mCloudBillboards.empty() ? 0 : mCloudTransforms.size(),
                            mCloudSpread);
        for (auto& bb : mCloudBillboards) {
            file << std::format("# cloud model: {}\n", bb->getMLP()->getPath().string());
        }
        file << std::format("# ground: {}, render mode: {}, diffuse only: {}\n", mRenderGround, mRenderMode,
                            mDiffuseOnly);
        file << std::format("# background: {}, lit by the sky: {}\n", mUseSky ? "physical sky" : "environment map",
                            mUseSky && mLightBySky);
        file << std::format("# light direction: {} {} {}\n", mLightDirection.x, mLightDirection.y, mLightDirection.z);
        file << std::format("# camera track: radius {}, height {}, target {} {} {}\n", mCameraTrackRadius,
                            mCameraTrackHeight, mCameraTrackTarget.x, mCameraTrackTarget.y, mCameraTrackTarget.z);
        file << std::format("# warm-up frames: {}, samples: {}\n", kPerformanceWarmupFrames, mPerformanceSampleCount);
    }

    NeuralBillboarding(uint32_t physicalDeviceIndex = 0) : App("Neural Billboarding", 1920, 1080)
    {
        // Create a Vulkan instance and device
        std::vector<const char*> extensions = {
#ifdef USE_COOP_VECTOR
            VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME,
            VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME,
#endif
        };

        VkPhysicalDeviceVulkan11Features vk11Features = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = VK_TRUE,
        };

        VkPhysicalDeviceVulkan12Features vk12Features = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = &vk11Features,
            .uniformAndStorageBuffer8BitAccess = VK_TRUE,
            .shaderFloat16 = VK_TRUE,
            .timelineSemaphore = VK_TRUE,
            .bufferDeviceAddress = VK_TRUE,
            .vulkanMemoryModel = VK_TRUE,
            .vulkanMemoryModelDeviceScope = VK_TRUE,
        };

        VkPhysicalDeviceVulkan13Features vk13Features = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .pNext = &vk12Features,
            .shaderDemoteToHelperInvocation = VK_TRUE,
            .synchronization2 = VK_TRUE,
            .dynamicRendering = VK_TRUE,
        };

        VkPhysicalDeviceVulkan14Features vk14Features = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
            .pNext = &vk13Features,
            .dynamicRenderingLocalRead = VK_TRUE,
        };

#ifdef USE_COOP_VECTOR
        VkPhysicalDeviceCooperativeVectorFeaturesNV coopVecFeatures = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV,
            .pNext = &vk14Features,
            .cooperativeVector = VK_TRUE,
        };

        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicatedCompositesFeatures = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
            .pNext = &coopVecFeatures,
            .shaderReplicatedComposites = VK_TRUE,
        };
        void* pFeatureChain = &replicatedCompositesFeatures;
#else
        void* pFeatureChain = &vk14Features;
#endif

        VkPhysicalDeviceFeatures2 features2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = pFeatureChain,
            .features =
                {
                    .samplerAnisotropy = VK_TRUE,
                    .pipelineStatisticsQuery = VK_TRUE,
                    .vertexPipelineStoresAndAtomics = VK_TRUE,
                    .fragmentStoresAndAtomics = VK_TRUE,
                    .shaderInt64 = VK_TRUE,
                },
        };

        uint32_t framesInFlightCount = 2;
        mpDevice = make_ptr<Device>(mpWindow, extensions, &features2, physicalDeviceIndex, framesInFlightCount);

        // Create a swapchain
        mpSwapchain = mpDevice->createSwapchain();

        // Create a pass
        uint32_t colorAttachmentCount = 1;
        bool useDepth = true;
        mpPass = mpDevice->createPass(mpSwapchain->getExtent(), mpSwapchain->getImageFormat(), colorAttachmentCount,
                                      useDepth, mpDevice->getSampleCount());

        // Create shader modules
        std::vector<ShaderDesc> shaderDesc;
        shaderDesc.emplace_back("NeuralBillboarding/Fullscreen.vert", "main", VK_SHADER_STAGE_VERTEX_BIT);
        shaderDesc.emplace_back("NeuralBillboarding/Environment.frag", "main", VK_SHADER_STAGE_FRAGMENT_BIT);
        auto pShaderEnvironment = mpDevice->createShader(shaderDesc);

        shaderDesc.clear();
        shaderDesc.emplace_back("NeuralBillboarding/Ground.vert", "main", VK_SHADER_STAGE_VERTEX_BIT);
        shaderDesc.emplace_back("NeuralBillboarding/Ground.frag", "main", VK_SHADER_STAGE_FRAGMENT_BIT);
        auto pShaderGround = mpDevice->createShader(shaderDesc);

        shaderDesc.clear();
        shaderDesc.emplace_back("NeuralBillboarding/VertexShader.vert", "main", VK_SHADER_STAGE_VERTEX_BIT);
        shaderDesc.emplace_back("NeuralBillboarding/Arrow.frag", "main", VK_SHADER_STAGE_FRAGMENT_BIT);
        auto pShaderArrow = mpDevice->createShader(shaderDesc);

        // Create pipelines
        PipelineDesc pipelineDesc(BillboardVertex::BindingDescriptions, BillboardVertex::AttributeDescriptions);

        std::vector<VkVertexInputBindingDescription> emptyBindingDescription;
        std::vector<VkVertexInputAttributeDescription> emptyAttributeDescription;
        PipelineDesc pipelineDescEnvMap = PipelineDesc(emptyBindingDescription, emptyAttributeDescription);
        pipelineDescEnvMap.depthTestEnable = VK_FALSE;

        PipelineDesc pipelineDescGround;

        mPipelines.resize(PIPELINE_COUNT);
        mPipelines[PIPELINE_ENVMAP] = mpDevice->createPipeline(mpPass, pShaderEnvironment, pipelineDescEnvMap);
        mPipelines[PIPELINE_ARROW] = mpDevice->createPipeline(mpPass, pShaderArrow, pipelineDesc);
        mPipelines[PIPELINE_GROUND] = mpDevice->createPipeline(mpPass, pShaderGround, pipelineDescGround);

        // Environment map, the alternative background to the physical sky
        std::filesystem::path environmentMapPath =
            std::filesystem::path(RES_DIR) / "environment" / "autumn_field_puresky_4k.hdr";
        if (std::filesystem::exists(environmentMapPath)) {
            mpEnvironmentMap = mpDevice->createTextureFromFile(TextureType::Texture2D, VK_FORMAT_R8G8B8A8_UNORM,
                                                               environmentMapPath, false);
            mPipelines[PIPELINE_ENVMAP]->getShader()->setResource("environmentMap", mpEnvironmentMap);
        } else {
            Log::Warning("{} not found, only the physical sky can be used as background", environmentMapPath.string());
        }

        // Load ground scene
        loadGround();

        // Initialize first cloud transform matrix
        glm::mat4 mat = glm::translate(glm::vec3(0.0f, 30.0f, 0.0f));
        mat = glm::scale(mat, glm::vec3(5.0f, 5.0f, 1.0f));
        mCloudTransforms.push_back(mat);

        // Initialize first tree transform matrix
        mat = glm::translate(glm::vec3(0.0f, 2.5f, 0.0f));
        mat = glm::scale(mat, glm::vec3(2.5f, 2.5f, 1.0f));
        mTreeTransforms.push_back(mat);

        // Setup vertices and transformation buffers
        createQuad();
        createArrow();
        updateUniforms();

        // Setup camera
        mpCamera = mpDevice->createCamera();
        mpCamera->setPosition(glm::vec3(20.0f, 10.0f, 0.0f));
        mpCamera->setTarget(glm::vec3(-20.0f, 2.0f, 0.0f));
        mpCamera->setFov(kCameraFov);
        mpCamera->setMoveSpeed(3.0f);
        mpCamera->setAspectRatio(mpSwapchain->getAspectRatio());

        attachSharedResources();

        // Sky whose sun follows the light, the alternative to the environment map
        mpSky = make_ptr<SkyAtmosphere>(mpDevice, mpPass, mpCamera);

        // Create query pool for timestamps
        createQueryPoolTimestamp();

        // Initialize GUI
        App::createGUI(mpDevice, mpPass);
    }

    ~NeuralBillboarding()
    {
        destroyQueryPoolTimestamp();

        App::destroyGUI(mpDevice);
    }

    void update(float delta)
    {
        // Wait for GPU to finish rendering and using shared resources
        mpSwapchain->waitForFence();

        // Rebuilds the sky's tables only when one of its settings changed
        mpSky->update();

        // Rebuilds the mask of the trees' shadows only when the trees or the light changed
        updateTreeShadowMask();

        // Y-Z & X-Z swap to fit coordinate system
        mLightDirection.x = sinf(mLightTheta) * sinf(mLightPhi);
        mLightDirection.y = cosf(mLightTheta);
        mLightDirection.z = sinf(mLightTheta) * cosf(mLightPhi);

        if (mPerformanceRun) {
            if (mCameraTrackAnimation > 1.0f) {
                // A key press stops the track
                mPerformanceRun = false;
                Log::Warning("Performance run aborted");
            } else if (mPerformanceFrame >= kPerformanceWarmupFrames + static_cast<uint32_t>(mPerformanceSampleCount)) {
                finishPerformanceRun();
            } else {
                // Fixed steps, so the frame rate does not decide where the camera is sampled
                uint32_t step =
                    mPerformanceFrame < kPerformanceWarmupFrames ? 0 : mPerformanceFrame - kPerformanceWarmupFrames;
                mCameraTrackAnimation = static_cast<float>(step) / static_cast<float>(mPerformanceSampleCount);
                cameraTrack(mpCamera, mCameraTrackAnimation);
                mPerformanceFrame++;
            }
        } else if (mCameraTrackAnimation < 1.0f) {
            // In real time, for capturing videos
            cameraTrack(mpCamera, mCameraTrackAnimation);
            mCameraTrackAnimation += mCameraTrackSpeed / 10000.0f * delta;
        }

        // The sun moving between just above the horizon and near the zenith and back, in real time, to show the
        // relighting in videos. The tree shadows follow it, which rebuilds their mask every frame.
        if (mSunSweep) {
            const float low = glm::radians(92.0f), high = glm::radians(170.0f); // Light angles, 180 is the zenith
            mLightTheta += mSunSweepDirection * glm::radians(mSunSweepSpeed) * delta;
            if (mLightTheta > high || mLightTheta < low) {
                mLightTheta = std::clamp(mLightTheta, low, high);
                mSunSweepDirection = -mSunSweepDirection;
            }
            updateUniforms();
        }

        if (!keyboardCapturedByGUI() && !mouseCapturedByGUI()) {
            mpCamera->update(mpWindow, delta, getCursorDelta());
        } else {
            // Keep the camera matrices of this frame updated (e.g. on the camera track) while the GUI has the input
            mpCamera->update();
        }
    }

    void render()
    {
        // Check if camera matrix and attachments need to be updated
        if (mpSwapchain->recreated()) {
            mpCamera->setAspectRatio(mpSwapchain->getAspectRatio());
            mpPass->update(mpSwapchain->getExtent());
        }

        // Time between the starts of two frames, in double precision as the float time of the app loses precision
        auto now = std::chrono::steady_clock::now();
        double cpuFrameTime = std::chrono::duration<double, std::milli>(now - mPreviousFrameStart).count();
        mPreviousFrameStart = now;

        // Acquire frame from swapchain and prepare rasterizer
        VkCommandBuffer cmd = mpSwapchain->acquireNextImage();

        // The fence of this frame in flight has been waited for, so its queries from the last time can be read before
        // they are reset, without waiting for the GPU
        uint32_t inFlightIndex = mpDevice->getFrameInFlightIndex();
        readQueries(inFlightIndex);

        // Reset timestamp counters
        vkCmdResetQueryPool(cmd, mQueryPool, TIMESTAMP_COUNT * inFlightIndex, TIMESTAMP_COUNT);
        vkCmdResetQueryPool(cmd, mStatisticsPool, STATISTICS_COUNT * inFlightIndex, STATISTICS_COUNT);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mQueryPool,
                             TIMESTAMP_COUNT * inFlightIndex + TIMESTAMP_FRAME_BEGIN);

        bool sampled = mPerformanceRun && mPerformanceFrame > kPerformanceWarmupFrames;
        mFrameQueries[inFlightIndex] = {
            .recorded = true,
            .trees = !mTreeBillboards.empty(),
            .clouds = !mCloudBillboards.empty(),
            .sampled = sampled,
            .frame = sampled ? mPerformanceFrame - kPerformanceWarmupFrames - 1 : 0,
            .angle = mCameraTrackAnimation,
            .cpuFrameTime = cpuFrameTime,
        };

        uploadModelMatrices();

        mpPass->begin(cmd, mSkyColor);

        // Render the background: the sky with its sun where the light comes from, or the environment map. The light
        // direction is the direction the light travels, so the sun is the opposite way.
        glm::vec2 viewport = glm::vec2(mpSwapchain->getExtent().width, mpSwapchain->getExtent().height);
        if (mUseSky) {
            mpSky->recordBackground(cmd, viewport, -mLightDirection);
        } else if (mpEnvironmentMap) {
            mPipelines[PIPELINE_ENVMAP]->bind(cmd);

            mPipelines[PIPELINE_ENVMAP]->getShader()->bindResources(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

            PushConstantMisc pushConstant = {
                .viewport = viewport,
            };
            vkCmdPushConstants(cmd, mPipelines[PIPELINE_ENVMAP]->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(PushConstantMisc), &pushConstant);

            vkCmdDraw(cmd, 3, 1, 0, 0);
        }

        // Lit by the sky, the billboards and the ground take the colour of the sunlight that reaches the ground, and
        // the clouds and the ground take the colour of the sky as their ambient light. Otherwise the light is white,
        // and the clouds keep their fixed colour grading.
        glm::vec3 lightColor = glm::vec3(1.0f);
        glm::vec3 cloudAmbient = mCloudGrading * glm::vec3(0.8f, 0.9f, 1.0f);
        glm::vec3 groundAmbient = glm::vec3(mGroundAmbientStrength);
        if (mUseSky && mLightBySky) {
            lightColor = mpSky->getSunColor(-mLightDirection);
            glm::vec3 skyColor = mpSky->getSkyColor(-mLightDirection);
            cloudAmbient = mSkyAmbientStrength * skyColor;
            groundAmbient = mGroundAmbientStrength * skyColor;
        }

        if (mRenderGround && mGroundAvailable) {
            mPipelines[PIPELINE_GROUND]->bind(cmd);

            auto pShader = mPipelines[PIPELINE_GROUND]->getShader();
            bindCamera(cmd, pShader);
            bindModel(cmd, pShader, 0);

            // The light direction is the direction the light travels, so the sun is the opposite way
            PushConstantGround pushConstant = {
                .sunDirection = -mLightDirection,
                .sunColor = lightColor,
                .ambientColor = groundAmbient,
            };
            vkCmdPushConstants(cmd, mPipelines[PIPELINE_GROUND]->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(PushConstantGround), &pushConstant);

            // The terrain textures share a set, so any of them identifies which one to bind
            auto textureInfo = pShader->getResourceInfo("forestLeavesDiff");
            if (textureInfo) {
                pShader->bindResources(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, textureInfo->set);
            }

            // Render ground scene
            mpGroundScene->getNode(mGroundNodeIdx).drawMeshes(cmd, mpGroundScene);
        }

        // Render light direction arrow
        if (mRenderLightVector) {
            mPipelines[PIPELINE_ARROW]->bind(cmd);
            vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);

            bindCamera(cmd, mPipelines[PIPELINE_ARROW]->getShader());
            bindModel(cmd, mPipelines[PIPELINE_ARROW]->getShader(), 1);

            PushConstantMisc pushConstant = {
                .color = glm::vec3(1.0f, 1.0f, 0.3f),
            };
            vkCmdPushConstants(cmd, mPipelines[PIPELINE_ARROW]->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(PushConstantMisc), &pushConstant);

            drawArrow(cmd);
        }

        // Render base vectors
        if (mRenderBaseVectors) {
            mPipelines[PIPELINE_ARROW]->bind(cmd);
            vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);

            glm::vec3 baseColors[] = {
                glm::vec3(1.0f, 0.0f, 0.0f),
                glm::vec3(0.0f, 1.0f, 0.0f),
                glm::vec3(0.0f, 0.0f, 1.0f),
            };

            for (uint32_t i = 0; i < 3; i++) {
                bindCamera(cmd, mPipelines[PIPELINE_ARROW]->getShader());
                bindModel(cmd, mPipelines[PIPELINE_ARROW]->getShader(), 2 + i);

                PushConstantMisc pushConstant = {
                    .color = baseColors[i],
                };
                vkCmdPushConstants(cmd, mPipelines[PIPELINE_ARROW]->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(PushConstantMisc), &pushConstant);

                drawArrow(cmd);
            }
        }

        // The trees are opaque cutouts and the clouds are blended, so the trees are drawn first. Anything
        // that blends has to come after everything it can be seen through.
        if (!mTreeBillboards.empty()) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mQueryPool,
                                 TIMESTAMP_COUNT * inFlightIndex + TIMESTAMP_TREE_BEGIN);
            vkCmdBeginQuery(cmd, mStatisticsPool, STATISTICS_COUNT * inFlightIndex + STATISTICS_TREE, 0);

            for (uint32_t i = 0; i < mTreeTransforms.size(); i++) {
                uint32_t m = i % count(mTreeBillboards);

                mTreeBillboards[m]->getPipeline()->bind(cmd);

                bindCamera(cmd, mTreeBillboards[m]->getShader());
                bindModel(cmd, mTreeBillboards[m]->getShader(), i + mModelUniformOffset + count(mCloudTransforms));
                mTreeBillboards[m]->bindMLP(cmd);
                mTreeBillboards[m]->bindTextures(cmd);

                PushConstant pushConstant = {
                    .lightDirection = mLightDirection,
                    .addResidual = mDiffuseOnly ? 0 : 1,
                    .ambientColorMultiplier = mTreeBillboards[m]->getAmbientColorMultiplier(),
                    .renderMode = mRenderMode,
                    .lightColor = lightColor,
                    .wireframe = mWireframeOverlay ? 1 : 0,
                };
                vkCmdPushConstants(cmd, mTreeBillboards[m]->getPipeline()->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(PushConstant), &pushConstant);

                drawQuad(cmd);
            }

            vkCmdEndQuery(cmd, mStatisticsPool, STATISTICS_COUNT * inFlightIndex + STATISTICS_TREE);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, mQueryPool,
                                 TIMESTAMP_COUNT * inFlightIndex + TIMESTAMP_TREE_END);
        }

        if (!mCloudBillboards.empty()) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mQueryPool,
                                 TIMESTAMP_COUNT * inFlightIndex + TIMESTAMP_CLOUD_BEGIN);
            vkCmdBeginQuery(cmd, mStatisticsPool, STATISTICS_COUNT * inFlightIndex + STATISTICS_CLOUD, 0);

            // Blending is not commutative, so the clouds have to be drawn back to front
            std::vector<uint32_t> renderOrder(mCloudTransforms.size());
            std::iota(renderOrder.begin(), renderOrder.end(), 0);

            if (mSortClouds) {
                // Depth along the view direction. The camera position only adds a constant to every billboard, so
                // it does not affect the ordering and is left out.
                const glm::vec3 dir = mpCamera->getDirection();
                std::sort(renderOrder.begin(), renderOrder.end(), [&](uint32_t a, uint32_t b) -> bool {
                    glm::vec3 aPos = glm::vec3(mCloudTransforms[a][3]);
                    glm::vec3 bPos = glm::vec3(mCloudTransforms[b][3]);
                    return glm::dot(aPos, dir) > glm::dot(bPos, dir);
                });
            }

            for (auto i : renderOrder) {
                uint32_t m = i % count(mCloudBillboards);

                mCloudBillboards[m]->getPipeline()->bind(cmd);

                bindCamera(cmd, mCloudBillboards[m]->getShader());
                bindModel(cmd, mCloudBillboards[m]->getShader(), i + mModelUniformOffset);
                mCloudBillboards[m]->bindMLP(cmd);

                PushConstant pushConstant = {
                    .lightDirection = mLightDirection,
                    .ambientColorMultiplier = cloudAmbient,
                    .renderMode = mRenderMode,
                    .lightColor = lightColor,
                    .wireframe = mWireframeOverlay ? 1 : 0,
                };
                vkCmdPushConstants(cmd, mCloudBillboards[m]->getPipeline()->getLayout(), VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(PushConstant), &pushConstant);

                drawQuad(cmd);
            }

            vkCmdEndQuery(cmd, mStatisticsPool, STATISTICS_COUNT * inFlightIndex + STATISTICS_CLOUD);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, mQueryPool,
                                 TIMESTAMP_COUNT * inFlightIndex + TIMESTAMP_CLOUD_END);
        }

        // Draw GUI. When it is hidden, the ImGui frame is still ended as App::renderGUI() would.
        if (mHideGUI) {
            ImGui::PopFont();
            ImGui::Render();
        } else {
            App::renderGUI(cmd);
        }

        // Submit command buffer to rasterizer and present swapchain frame
        mpPass->end(cmd);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mQueryPool,
                             TIMESTAMP_COUNT * inFlightIndex + TIMESTAMP_FRAME_END);
        mpSwapchain->present(cmd, mpPass->getOutput());

        // The queries are read when this frame in flight comes around again, in readQueries()
    }

    void appGUI(ImGuiContext* pContext)
    {
        ImGui::SetCurrentContext(pContext);

        std::vector<ptr<Pipeline>> allPipelines(mPipelines);
        for (auto& bb : mCloudBillboards) {
            allPipelines.push_back(bb->getPipeline());
        }
        for (auto& bb : mTreeBillboards) {
            allPipelines.push_back(bb->getPipeline());
        }
        App::baseGUI(mpDevice, mpSwapchain, allPipelines);

        if (ImGui::Begin("Neural Billboards")) {
            if (ImGui::CollapsingHeader("Clouds", ImGuiTreeNodeFlags_DefaultOpen)) {
                // For loaded MLPs, show remove button and path
                for (uint32_t i = 0; i < count(mCloudBillboards); i++) {
                    if (ImGui::Button(std::format("-##{}", i).c_str())) {
                        mCloudBillboards.erase(mCloudBillboards.begin() + i);
                        break;
                    }
                    ImGui::SameLine();
                    ImGui::Text("MLP: %s", mCloudBillboards[i]->getMLP()->getPath().string().c_str());
                }

                if (ImGui::Button("+##Cloud")) {
                    std::string path = OpenFile(mpWindow, "MLP files (*.mlp)\0*.MLP\0All\0*.*\0");
                    if (!path.empty()) {
                        addCloud(path);
                    }
                }

                ImGui::Separator();

                if (!mCloudBillboards.empty()) {
                    ImGui::Text("Render time: %10.3f ms, %llu fragments",
                                timestampDuration(TIMESTAMP_CLOUD_BEGIN, TIMESTAMP_CLOUD_END),
                                static_cast<unsigned long long>(mFragmentCounts[STATISTICS_CLOUD]));
                }

                int cloudCount = static_cast<int>(mCloudTransforms.size());
                if (ImGui::SliderInt("Cloud count", &cloudCount, 1, 150)) {
                    mCloudTransforms.resize(cloudCount);
                    setCloudUniforms();
                }

                if (ImGui::SliderFloat("Cloud spread", &mCloudSpread, 0.0f, 500.0f)) {
                    setCloudUniforms();
                }

                ImGui::Checkbox("Sort clouds before rendering", &mSortClouds);
                ImGui::SliderFloat("Cloud colour grading", &mCloudGrading, 0.0f, 1.0f);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("A bluish ambient added to the clouds when they are not lit by the sky. "
                                      "Not part of the model: at 0, the clouds are as the model renders them.");
                }
            }

            if (ImGui::CollapsingHeader("Trees")) {
                // For loaded MLPs, show remove button and path
                for (uint32_t i = 0; i < count(mTreeBillboards); i++) {
                    if (ImGui::Button(std::format("-##{}", i).c_str())) {
                        mTreeBillboards.erase(mTreeBillboards.begin() + i);
                        break;
                    }
                    ImGui::SameLine();
                    ImGui::Text("MLP: %s", mTreeBillboards[i]->getMLP()->getPath().string().c_str());
                }

                if (ImGui::Button("+##Tree")) {
                    std::string path = OpenFile(mpWindow, "TREE files (*.tree)\0*.TREE\0All\0*.*\0");
                    if (!path.empty()) {
                        addTree(path);
                    }
                }

                ImGui::Separator();

                if (!mTreeBillboards.empty()) {
                    ImGui::Text("Render time: %10.3f ms, %llu fragments",
                                timestampDuration(TIMESTAMP_TREE_BEGIN, TIMESTAMP_TREE_END),
                                static_cast<unsigned long long>(mFragmentCounts[STATISTICS_TREE]));
                }

                int treeCount = static_cast<int>(mTreeTransforms.size());
                if (ImGui::SliderInt("Tree count", &treeCount, 1, 5000)) {
                    mTreeTransforms.resize(treeCount);
                    setTreeUniforms();
                }

                ImGui::Checkbox("Show diffuse shading only", &mDiffuseOnly);

                ImGui::Checkbox("Tree shadows", &mRenderTreeShadows);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("A soft shadow on the ground under every tree, shifted away from the sun. "
                                      "Drawn with the ground only.");
                }
                if (mRenderTreeShadows) {
                    ImGui::SliderFloat("Shadow strength", &mTreeShadowStrength, 0.0f, 1.0f);
                }
            }

            if (ImGui::CollapsingHeader("Misc Settings")) {
                const char* renderModes[] = {"MLP", "UV", "View (cloud) / Normal (tree)", "Light", "Wireframe"};
                ImGui::Combo("Render mode", &mRenderMode, renderModes, IM_ARRAYSIZE(renderModes));
                ImGui::Checkbox("Wireframe overlay", &mWireframeOverlay);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("The edges and diagonal of every billboard quad over the shaded billboards. "
                                      "The Wireframe render mode shows the quads alone.");
                }

                if (mGroundAvailable) {
                    ImGui::Checkbox("Render ground", &mRenderGround);
                }
                ImGui::Checkbox("Render light vector", &mRenderLightVector);
                ImGui::Checkbox("Render origin base vectors", &mRenderBaseVectors);
                ImGui::ColorEdit4("Sky color", &mSkyColor.x);

                if (mpEnvironmentMap) {
                    ImGui::Checkbox("Physical sky", &mUseSky);
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip(
                            "A sky model whose sun follows the light direction. Off: the environment map.");
                    }
                }
                if (mUseSky) {
                    ImGui::Checkbox("Light billboards by the sky", &mLightBySky);
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Multiply the billboards and the ground by the colour of the sunlight, which "
                                          "reddens towards the horizon, and give the clouds and the ground the colour "
                                          "of the sky as ambient light.");
                    }
                    if (mLightBySky) {
                        ImGui::SliderFloat("Cloud sky ambient", &mSkyAmbientStrength, 0.0f, 1.0f);
                    }
                }
                if (mRenderGround && mGroundAvailable) {
                    ImGui::SliderFloat("Ground ambient", &mGroundAmbientStrength, 0.0f, 1.0f);
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Light from the sky on the ground, white, or the colour of the sky when "
                                          "the billboards are lit by the sky");
                    }
                }
                if (mUseSky) {
                    if (ImGui::TreeNode("Sky")) {
                        mpSky->renderGUI();
                        ImGui::TreePop();
                    }
                }

                ImGui::SeparatorText("Light controls");

                if (ImGui::SliderAngle("Light Theta", &mLightTheta, 0.0f, 180.0f)) {
                    updateUniforms();
                }
                if (ImGui::SliderAngle("Light Phi", &mLightPhi, 0.0f, 360.0f)) {
                    updateUniforms();
                }

                ImGui::Text("Light vector: (%5.3f, %5.3f, %5.3f)", mLightDirection.x, mLightDirection.y,
                            mLightDirection.z);

                ImGui::SeparatorText("Camera controls");
                ImGui::SliderFloat("Camera height", &mCameraTrackHeight, 0.0f, 100.0f);
                ImGui::SliderFloat("Camera radius", &mCameraTrackRadius, 0.0f, 500.0f);
                ImGui::DragFloat3("Camera target", &mCameraTrackTarget.x, 0.1f);
                ImGui::SliderInt("Camera track speed", &mCameraTrackSpeed, -500, 500);

                // Head-on views of the first cloud and the first tree
                if (ImGui::Button("Look at cloud") && !mCloudTransforms.empty()) {
                    lookAtBillboard(mCloudTransforms[0], false);
                }
                ImGui::SameLine();
                if (ImGui::Button("Look at tree") && !mTreeTransforms.empty()) {
                    lookAtBillboard(mTreeTransforms[0], true);
                }

                // Save and restore the camera and the light, e.g. to take the same shot with another MLP precision
                if (ImGui::Button("Save view")) {
                    std::ofstream file(kViewFile);
                    glm::vec3 p = mpCamera->getPosition();
                    glm::vec3 d = mpCamera->getDirection();
                    file << p.x << " " << p.y << " " << p.z << "\n"
                         << d.x << " " << d.y << " " << d.z << "\n"
                         << mLightTheta << " " << mLightPhi << "\n";
                    Log::Info("View saved to {}", kViewFile);
                }
                ImGui::SameLine();
                if (ImGui::Button("Load view")) {
                    std::ifstream file(kViewFile);
                    glm::vec3 p, d;
                    if (file >> p.x >> p.y >> p.z >> d.x >> d.y >> d.z >> mLightTheta >> mLightPhi) {
                        mCameraTrackAnimation = 2.0f; // Stop the track, which would move the camera
                        mpCamera->setPosition(p);
                        mpCamera->setTarget(p + d);
                        updateUniforms();
                        Log::Info("View loaded from {}", kViewFile);
                    } else {
                        Log::Error("Could not read a view from {}", kViewFile);
                    }
                }

                // For videos: the track in real time, the sun moving, and no GUI in the frame
                if (ImGui::Button("Play camera track (T)")) {
                    startCameraTrack();
                }
                ImGui::SameLine();
                if (ImGui::Button("Hide GUI (H)")) {
                    mHideGUI = true;
                }
                ImGui::Checkbox("Sweep the sun (L)", &mSunSweep);
                if (mSunSweep) {
                    ImGui::SliderFloat("Sun sweep speed", &mSunSweepSpeed, 1.0f, 30.0f, "%.0f deg/s");
                }

                ImGui::InputInt("Performance samples", &mPerformanceSampleCount, 100, 1000);
                mPerformanceSampleCount = std::max(mPerformanceSampleCount, 1);
                if (ImGui::Button("Performance run")) {
                    startPerformanceRun();
                }
                if (mPerformanceRun) {
                    ImGui::SameLine();
                    ImGui::Text("frame %u of %u", mPerformanceFrame,
                                kPerformanceWarmupFrames + static_cast<uint32_t>(mPerformanceSampleCount));
                }
                ImGui::Text("GPU frame time: %10.3f ms", timestampDuration(TIMESTAMP_FRAME_BEGIN, TIMESTAMP_FRAME_END));
            }
        }

        ImGui::End();
    }

    void appKeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods)
    {
        std::vector<ptr<Pipeline>> allPipelines(mPipelines);
        for (auto& bb : mCloudBillboards) {
            allPipelines.push_back(bb->getPipeline());
        }
        for (auto& bb : mTreeBillboards) {
            allPipelines.push_back(bb->getPipeline());
        }

        App::baseKeyCallback(window, key, scancode, action, mods, mpDevice, mpSwapchain, allPipelines);

        // Keys for capturing videos, which must not stop the camera track
        bool videoKey = key == GLFW_KEY_H || key == GLFW_KEY_L || key == GLFW_KEY_T || key == GLFW_KEY_F11 ||
                        key == GLFW_KEY_F12 || key == GLFW_KEY_V;
        if (action == GLFW_PRESS && !videoKey) {
            mCameraTrackAnimation = 2.0f;
        }
        if (action != GLFW_PRESS || keyboardCapturedByGUI()) {
            return;
        }

        if (key == GLFW_KEY_P) {
            startPerformanceRun();
        } else if (key == GLFW_KEY_T) {
            startCameraTrack();
        } else if (key == GLFW_KEY_H) {
            mHideGUI = !mHideGUI;
        } else if (key == GLFW_KEY_L) {
            mSunSweep = !mSunSweep;
        }
    }

    // The camera track in real time, for capturing videos. The performance run instead moves the camera by a fixed
    // step per frame.
    void startCameraTrack()
    {
        mPerformanceRun = false;
        mCameraTrackAnimation = 0.0f;
        cameraTrack(mpCamera, mCameraTrackAnimation);
    }

    void appCursorPosCallback(GLFWwindow* pWindow, double xPos, double yPos)
    {
        App::baseCursorPosCallback(pWindow, xPos, yPos);
    }

    void appMouseButtonCallback(GLFWwindow* pWindow, int button, int action, int mods)
    {
        App::baseMouseButtonCallback(pWindow, button, action, mods, mpCamera);
    }

    // Load a cloud model (.mlp). Returns false, with an error in the log, if it could not be loaded.
    bool addCloud(const std::filesystem::path& path)
    {
        auto pBillboard = make_ptr<CloudBillboard>(mpDevice, mpPass, path);
        if (!pBillboard->isValid()) {
            return false;
        }
        mCloudBillboards.push_back(pBillboard);
        attachSharedResources();
        return true;
    }

    // Load a foliage model (.tree). Returns false, with an error in the log, if it could not be loaded.
    bool addTree(const std::filesystem::path& path)
    {
        auto pBillboard = make_ptr<TreeBillboard>(mpDevice, mpPass, path, mpTextureHeightMap);
        if (!pBillboard->isValid()) {
            return false;
        }
        mTreeBillboards.push_back(pBillboard);
        attachSharedResources();
        setTreeUniforms(); // Sizes and offsets come from the models
        return true;
    }

    // Load the given models, or the trained models in the resources if none are given, and spread them over the
    // scene
    void loadScene(const std::vector<std::filesystem::path>& trees, const std::vector<std::filesystem::path>& clouds)
    {
        std::vector<std::filesystem::path> treePaths = trees;
        std::vector<std::filesystem::path> cloudPaths = clouds;
        if (trees.empty() && clouds.empty()) {
            const std::filesystem::path res = RES_DIR;
            for (const char* name : {"broadleaf", "jacaranda", "othonna"}) {
                treePaths.push_back(res / "trees" / name / "model.tree");
            }
            for (const char* name : {"cloud3", "cloud5", "cloud7"}) {
                cloudPaths.push_back(res / "clouds" / (std::string(name) + ".mlp"));
            }
            if (!std::filesystem::exists(treePaths[0]) && !std::filesystem::exists(cloudPaths[0])) {
                Log::Warning("No trained models found in {}. Configure the project with CMake to download the "
                             "resources, or add models in the GUI.",
                             res.string());
                return;
            }
        }

        for (const auto& path : treePaths) {
            addTree(path);
        }
        for (const auto& path : cloudPaths) {
            addCloud(path);
        }

        if (trees.empty() && clouds.empty()) {
            mTreeTransforms.resize(kDefaultTreeCount);
            mCloudTransforms.resize(kDefaultCloudCount);
            mRenderGround = mGroundAvailable;
        }
        setTreeUniforms();
        setCloudUniforms();
    }

private:
    ptr<Device> mpDevice;
    ptr<Swapchain> mpSwapchain;
    ptr<Pass> mpPass;
    std::vector<ptr<Pipeline>> mPipelines;

    ptr<Camera> mpCamera;

    bool mRenderTreeShadows = false;
    float mTreeShadowStrength = 0.7f;
    ptr<Texture> mpTreeShadowMask;
    std::vector<float> mGroundHeights; // At the vertices of the ground mesh's grid, in world units
    uint32_t mGroundGridSize = 0;

    uint32_t mTreeLayoutGeneration = 0; // Counts the times the trees were placed, so that the mask follows them
    std::tuple<bool, float, float, float, float, size_t, size_t, uint32_t> mTreeShadowKey;

    ptr<Buffer> mpQuadVertexBuffer;
    ptr<Buffer> mpQuadIndexBuffer;
    uint32_t mQuadIndexCount = 0;

    ptr<Buffer> mpArrowVertexBuffer;
    ptr<Buffer> mpArrowIndexBuffer;
    uint32_t mArrowIndexCount = 0;

    ptr<DynamicBuffer> mpModelUniform;
    const uint32_t mModelUniformOffset = 5; // How many non-MLP model uniforms there are
    uint32_t mModelUniformDirtyFrames = 0;  // Frames in flight that still need their copy of the matrices written

    std::vector<ptr<CloudBillboard>> mCloudBillboards;
    std::vector<ptr<TreeBillboard>> mTreeBillboards;

    std::vector<glm::mat4> mCloudTransforms;
    std::vector<glm::mat4> mTreeTransforms;
    float mCloudSpread = 100.0f; // Radius of the disc the clouds are spread over

    VkQueryPool mQueryPool;
    VkQueryPool mStatisticsPool;
    uint64_t mTimestamps[TIMESTAMP_COUNT] = {};      // Of the last frame read back
    uint64_t mFragmentCounts[STATISTICS_COUNT] = {}; // Of the last frame read back
    std::vector<FrameQueries> mFrameQueries;
    std::chrono::steady_clock::time_point mPreviousFrameStart = std::chrono::steady_clock::now();

    bool mDiffuseOnly = false;
    bool mWireframeOverlay = false;
    bool mHideGUI = false;
    bool mSunSweep = false;
    float mSunSweepSpeed = 5.0f; // Degrees per second
    float mSunSweepDirection = 1.0f;
    int mRenderMode = 0;
    float mLightTheta = static_cast<float>(3.0f * M_PI_4);
    float mLightPhi = static_cast<float>(M_PI);
    glm::vec3 mLightDirection = {0.0f, 1.0f, 0.0f};

    ptr<Texture> mpEnvironmentMap;
    ptr<SkyAtmosphere> mpSky;
    bool mUseSky = true;
    bool mLightBySky = false;
    // Scale of the sky-coloured ambient light on the clouds, whose luminance is 1 for a sun 45 degrees up
    float mSkyAmbientStrength = 0.35f;
    float mGroundAmbientStrength = 0.25f;
    // A bluish ambient added to the clouds when they are not lit by the sky. Not part of the model.
    float mCloudGrading = 0.4f;

    bool mGroundAvailable = false; // Whether the terrain was found in the resources
    ptr<Scene> mpGroundScene;
    uint32_t mGroundNodeIdx = 0;
    ptr<Texture> mpTextureHeightMap;
    std::vector<ptr<Texture>> mGroundTextures;

    bool mRenderBaseVectors = false;
    bool mRenderLightVector = false;
    bool mRenderGround = false;
    glm::vec4 mSkyColor = glm::vec4(204.0f / 255.0f, 230.0f / 255.0f, 255.0f / 255.0f, 1.0f);

    float mCameraTrackHeight = 30.0f;
    float mCameraTrackRadius = 50.0f;
    glm::vec3 mCameraTrackTarget = glm::vec3(0.0f, 5.0f, 0.0f);
    float mCameraTrackAnimation = 2.0f;
    int32_t mCameraTrackSpeed = 100;

    bool mSortClouds = true; // Blended geometry has to be drawn back to front

    bool mPerformanceRun = false;
    uint32_t mPerformanceFrame = 0; // Frames rendered in the run, warm-up included
    int mPerformanceSampleCount = 3600;
    std::vector<PerformanceSample> mPerformanceSamples;
};

static void printUsage(const char* program)
{
    std::printf("Usage: %s [device index] [--tree FILE.tree]... [--cloud FILE.mlp]...\n"
                "\n"
                "  device index       Index of the physical device to use (default 0)\n"
                "  --tree FILE.tree   Load a foliage model, can be repeated\n"
                "  --cloud FILE.mlp   Load a cloud model, can be repeated\n"
                "\n"
                "Without --tree and --cloud, the trained models in the resources folder are loaded.\n",
                program);
}

int main(int argc, char* argv[])
{
    uint32_t physicalDeviceIndex = 0;
    std::vector<std::filesystem::path> trees, clouds;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--tree" && i + 1 < argc) {
            trees.push_back(argv[++i]);
        } else if (arg == "--cloud" && i + 1 < argc) {
            clouds.push_back(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (!arg.empty() && std::all_of(arg.begin(), arg.end(), [](char c) { return std::isdigit(c); })) {
            physicalDeviceIndex = static_cast<uint32_t>(std::stoul(arg));
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n\n", arg.c_str());
            printUsage(argv[0]);
            return 1;
        }
    }

    NeuralBillboarding app = NeuralBillboarding(physicalDeviceIndex);
    app.loadScene(trees, clouds);
    app.run();
    return 0;
}
