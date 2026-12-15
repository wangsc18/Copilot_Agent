#include "XPlaneVersion.h"

namespace adaptive {

XPlaneVersionParts decode_xplane_version(int encoded_version) {
    if (encoded_version <= 0) return {};

    // Modern SDK values include one lower-order digit beyond the minor version
    // (for example, both 11550 and 11551 identify X-Plane 11.55).
    if (encoded_version >= 1'000) {
        return {encoded_version / 1'000, (encoded_version % 1'000) / 10};
    }

    // Retain the legacy three-digit encoding documented by the SDK (606 = 6.06).
    return {encoded_version / 100, encoded_version % 100};
}

}  // namespace adaptive
