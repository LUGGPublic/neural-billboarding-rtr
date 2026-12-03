#pragma once

#include "Mandrill.h"

#include "NeuralBillboard.h"

using namespace Mandrill;

class CloudBillboard : public NeuralBillboard
{
public:
    MANDRILL_NON_COPYABLE(CloudBillboard)

    /// Load a cloud model from an .mlp file. Check isValid() afterwards.
    CloudBillboard(ptr<Device> pDevice, ptr<Pass> pPass, const std::filesystem::path& modelPath);
};
