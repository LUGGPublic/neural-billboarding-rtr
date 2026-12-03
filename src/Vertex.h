#pragma once

#include "Mandrill.h"

namespace BillboardVertex
{
    struct Vertex {
        glm::vec3 position;
        glm::vec2 texCoord;
    };

    static std::vector<VkVertexInputBindingDescription> BindingDescriptions = {{
        .binding = 0,
        .stride = sizeof(BillboardVertex::Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    }};

    static std::vector<VkVertexInputAttributeDescription> AttributeDescriptions = {{
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = 0,
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = offsetof(BillboardVertex::Vertex, texCoord),
        },
    }};
} // namespace BillboardVertex
