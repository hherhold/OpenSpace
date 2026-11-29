/*****************************************************************************************
 *                                                                                       *
 * OpenSpace                                                                             *
 *                                                                                       *
 * Copyright (c) 2014-2026                                                               *
 *                                                                                       *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this  *
 * software and associated documentation files (the "Software"), to deal in the Software *
 * without restriction, including without limitation the rights to use, copy, modify,    *
 * merge, publish, distribute, sublicense, and/or sell copies of the Software, and to    *
 * permit persons to whom the Software is furnished to do so, subject to the following   *
 * conditions:                                                                           *
 *                                                                                       *
 * The above copyright notice and this permission notice shall be included in all copies *
 * or substantial portions of the Software.                                              *
 *                                                                                       *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,   *
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A         *
 * PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT    *
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF  *
 * CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE  *
 * OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                                         *
 ****************************************************************************************/

#ifndef __OPENSPACE_MODULE_PARTICLELIFE___RENDERABLEPARTICLELIFE___H__
#define __OPENSPACE_MODULE_PARTICLELIFE___RENDERABLEPARTICLELIFE___H__

#include <openspace/rendering/renderable.h>

#include <openspace/opengl/gl.h>
#include <openspace/opengl/uniformcache.h>
#include <openspace/properties/list/doublelistproperty.h>
#include <openspace/properties/misc/optionproperty.h>
#include <openspace/properties/misc/triggerproperty.h>
#include <openspace/properties/scalar/boolproperty.h>
#include <openspace/properties/scalar/floatproperty.h>
#include <openspace/properties/scalar/intproperty.h>
#include <array>
#include <memory>

namespace openspace {

namespace opengl { class ProgramObject; }

/**
 * A "Particle Life" simulation that runs on the GPU. Particles of different types attract
 * or repel each other according to an attraction matrix, and the simulation is advanced
 * with compute shaders every frame. The simulation box extends from -1 to 1 in each
 * dimension of the local coordinate system, and its boundary can wrap around, bounce the
 * particles back, or let them move freely.
 */
class RenderableParticleLife : public Renderable {
public:
    explicit RenderableParticleLife(const Dictionary& dictionary);
    ~RenderableParticleLife() override = default;

    void initializeGL() override;
    void deinitializeGL() override;

    void update(const UpdateData& data) override;
    void render(const RenderData& data, RendererTasks& rendererTask) override;

    static openspace::Documentation Documentation();

private:
    /// Creates new particles from the current seed and uploads them to the GPU
    void initializeParticles();

    /// Fills the attraction matrix with random values based on the seed and the number of
    /// previous randomizations
    void randomizeAttraction();

    /// Advances the simulation by one time step
    void step();

    /// Rebuilds all shader programs whose source files have changed
    void rebuildDirtyPrograms();

    IntProperty _nParticles;
    IntProperty _nTypes;
    IntProperty _dimensions;
    OptionProperty _boundary;
    OptionProperty _startShape;
    DoubleListProperty _attraction;
    FloatProperty _interactionRadius;
    FloatProperty _beta;
    FloatProperty _forceFactor;
    FloatProperty _frictionHalfLife;
    FloatProperty _timeStep;
    FloatProperty _simulationSpeed;
    IntProperty _maxStepsPerFrame;
    FloatProperty _particleSize;
    BoolProperty _sphereShading;
    IntProperty _seed;
    TriggerProperty _randomize;
    TriggerProperty _reset;

    std::unique_ptr<opengl::ProgramObject> _binProgram;
    std::unique_ptr<opengl::ProgramObject> _scanProgram;
    std::unique_ptr<opengl::ProgramObject> _scatterProgram;
    std::unique_ptr<opengl::ProgramObject> _stepProgram;
    std::unique_ptr<opengl::ProgramObject> _renderProgram;

    UniformCache(nParticles, gridResolution) _uniformCacheBin;
    UniformCache(nCells) _uniformCacheScan;
    UniformCache(nParticles) _uniformCacheScatter;
    UniformCache(
        nParticles, gridResolution, nTypes, attraction, interactionRadius, beta,
        forceFactor, friction, timeStep, dimensions, boundary
    ) _uniformCacheStep;
    UniformCache(
        modelViewTransform, projectionTransform, particleRadius, viewportHeight,
        sphereShading, nTypes, opacity, interpolation, boundary
    ) _uniformCacheRender;

    /// Two particle buffers that are alternately read from and written to
    std::array<GLuint, 2> _particleBuffers = { 0, 0 };
    /// The index into `_particleBuffers` that holds the most recent particle state
    int _currentBuffer = 0;
    /// The number of particles that are stored in the particle buffers
    int _nAllocatedParticles = 0;

    GLuint _cellCountBuffer = 0;
    GLuint _cellStartBuffer = 0;
    GLuint _particleCellBuffer = 0;
    GLuint _sortedIndexBuffer = 0;
    GLuint _vao = 0;

    /// Simulated time (in seconds) that has not yet been consumed by a time step
    double _timeAccumulator = 0.0;
    /// Counts the number of randomizations so that each one produces a new matrix
    unsigned int _nRandomizations = 0;
    bool _particlesAreDirty = true;
};

} // namespace openspace

#endif // __OPENSPACE_MODULE_PARTICLELIFE___RENDERABLEPARTICLELIFE___H__
