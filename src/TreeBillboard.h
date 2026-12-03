#pragma once

#include "Mandrill.h"

#include "NeuralBillboard.h"

using namespace Mandrill;

class TreeBillboard : public NeuralBillboard
{
public:
    MANDRILL_NON_COPYABLE(TreeBillboard)

    /// <summary>
    /// Load a foliage model from a .tree file, a text file with one value per line:
    ///   path of the .mlp file
    ///   path of the albedo texture
    ///   path of the normal texture
    ///   ambient coefficient k_a, red, green and blue on one line each
    ///   scale: half the width and height of the billboard, in world units
    ///   vertical offset of the billboard's bottom edge from the ground
    /// Relative paths are relative to the folder of the .tree file. Check isValid() afterwards.
    /// </summary>
    TreeBillboard(ptr<Device> pDevice, ptr<Pass> pPass, const std::filesystem::path& modelPath,
                  ptr<Texture> pHeightMap);

    void bindTextures(VkCommandBuffer cmd);

    glm::vec3 getAmbientColorMultiplier() const
    {
        return mAmbientColorMultiplier;
    }

    float getScale() const
    {
        return mScale;
    }

    float getOffset() const
    {
        return mOffset;
    }

private:
    void attachTextures();

    ptr<Texture> mpHeightMap;
    ptr<Texture> mpAlbedoTexture;
    ptr<Texture> mpNormalTexture;
    glm::vec3 mAmbientColorMultiplier = glm::vec3(0.05f);
    float mScale = 1.0f;
    float mOffset = 0.0f;
};
