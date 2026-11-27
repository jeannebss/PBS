#pragma once
#include "Types.h"

// Shared terrain: cliff, basin, rock.
// Placeholder: no terrain yet, collide() does nothing (only the SPH box applies).
// TODO: geometry + queries (closest point + normal, surface height, lip, outline)
class Scene {
public:
    // push particles out of the terrain; damping = fraction of normal velocity kept
    void collide(WaterParticles& /*water*/, double /*damping*/) const {}
};
