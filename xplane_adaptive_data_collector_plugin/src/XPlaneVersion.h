#pragma once

namespace adaptive {

struct XPlaneVersionParts {
    int major = 0;
    int minor = 0;
};

XPlaneVersionParts decode_xplane_version(int encoded_version);

}  // namespace adaptive
