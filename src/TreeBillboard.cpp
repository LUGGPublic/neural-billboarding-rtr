#include "TreeBillboard.h"

#include "Vertex.h"

TreeBillboard::TreeBillboard(ptr<Device> pDevice, ptr<Pass> pPass, const std::filesystem::path& modelPath,
                             ptr<Texture> pHeightMap)
    : NeuralBillboard(pDevice, pPass, "NeuralBillboarding/BillboardTree.vert", "NeuralBillboarding/BillboardTree.frag"),
      mpHeightMap(pHeightMap)
{
    // Opaque cutout: no blending
    PipelineDesc desc(BillboardVertex::BindingDescriptions, BillboardVertex::AttributeDescriptions);

    mpPipeline = mpDevice->createPipeline(mpPass, mpShader, desc);

    std::ifstream is(modelPath);
    if (!is.is_open()) {
        Log::Error("Unable to open {}", modelPath.string());
        return;
    }

    auto trim = [](const std::string& s) -> std::string {
        auto wsfront = std::find_if_not(s.begin(), s.end(), [](int c) { return std::isspace(c); });
        auto wsback = std::find_if_not(s.rbegin(), s.rend(), [](int c) { return std::isspace(c); }).base();
        return (wsback <= wsfront ? std::string() : std::string(wsfront, wsback));
    };

    std::vector<std::string> lines;
    for (std::string line; std::getline(is, line);) {
        line = trim(line);
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    if (lines.size() < 8) {
        Log::Error("{}: expected 8 lines (mlp, albedo, normal, k_a r g b, scale, offset), found {}", modelPath.string(),
                   lines.size());
        return;
    }

    // Relative paths are relative to the .tree file
    auto resolve = [&](const std::string& path) {
        std::filesystem::path p(path);
        return p.is_absolute() ? p : modelPath.parent_path() / p;
    };
    std::filesystem::path mlpPath = resolve(lines[0]);
    std::filesystem::path albedoPath = resolve(lines[1]);
    std::filesystem::path normalPath = resolve(lines[2]);

    try {
        mAmbientColorMultiplier = glm::vec3(std::stof(lines[3]), std::stof(lines[4]), std::stof(lines[5]));
        mScale = std::stof(lines[6]);
        mOffset = std::stof(lines[7]);
    } catch (const std::exception&) {
        Log::Error("{}: lines 4-8 must be numbers", modelPath.string());
        return;
    }

    for (const auto& path : {albedoPath, normalPath}) {
        if (!std::filesystem::exists(path)) {
            Log::Error("{}: {} does not exist", modelPath.string(), path.string());
            return;
        }
    }

    mpMLP = make_ptr<EncodedMLP>(mpDevice, mlpPath, mSpecializationConstants);
    if (!mpMLP->isValid()) {
        return;
    }
    mpMLP->attachTo(mpShader);

    // Recreate the pipeline with the specialization constants of the loaded MLP
    mpPipeline->recreate();

    mpAlbedoTexture =
        mpDevice->createTextureFromFile(TextureType::Texture2D, VK_FORMAT_R8G8B8A8_UNORM, albedoPath, true);
    mpNormalTexture =
        mpDevice->createTextureFromFile(TextureType::Texture2D, VK_FORMAT_R8G8B8A8_UNORM, normalPath, true);
    attachTextures();
}

void TreeBillboard::attachTextures()
{
    mpShader->setResource("heightMap", mpHeightMap);
    mpShader->setResource("albedoTexture", mpAlbedoTexture);
    mpShader->setResource("normalTexture", mpNormalTexture);
}

void TreeBillboard::bindTextures(VkCommandBuffer cmd)
{
    auto info = mpShader->getResourceInfo("albedoTexture");
    if (info) {
        mpShader->bindResources(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, info->set);
    }
}
