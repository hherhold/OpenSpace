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

#include <modules/particlelife/rendering/renderableparticlelife.h>

#include <openspace/camera/camera.h>
#include <openspace/documentation/documentation.h>
#include <openspace/engine/globals.h>
#include <openspace/filesystem/filesystem.h>
#include <openspace/glm.h>
#include <openspace/misc/dictionary.h>
#include <openspace/misc/profiling.h>
#include <openspace/opengl/openglstatecache.h>
#include <openspace/opengl/programobject.h>
#include <openspace/opengl/shaderobject.h>
#include <openspace/rendering/renderengine.h>
#include <openspace/util/time.h>
#include <openspace/util/timemanager.h>
#include <openspace/util/updatestructures.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {
    using namespace openspace;

    // The maximum number of particle types. This has to match the size of the
    // `attraction` uniform array in `step_cs.glsl`
    constexpr int MaxTypes = 8;

    // The maximum number of grid cells along each axis of the acceleration grid
    constexpr int MaxGridResolution = 64;

    // This has to match the `local_size_x` of the per-particle compute shaders
    constexpr GLuint WorkGroupSize = 256;

    // The layout of a single particle on the GPU (std430). The type of the particle is
    // stored in the w component of the position
    struct Particle {
        glm::vec4 position;
        glm::vec4 velocity;
    };

    constexpr IntPropertyInfo NumberOfParticlesInfo = {
        .identifier = "NumberOfParticles",
        .name = "Number of particles",
        .description = "The number of particles in the simulation. Changing this value "
            "restarts the simulation.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 20000,
            .minMax = { 1, 1000000 }
        }
    };

    constexpr IntPropertyInfo NumberOfTypesInfo = {
        .identifier = "NumberOfTypes",
        .name = "Number of types",
        .description = "The number of different particle types. Each type is drawn in "
            "its own color. Changing this value restarts the simulation and creates a "
            "new random attraction matrix.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 6,
            .minMax = { 1, MaxTypes }
        }
    };

    constexpr IntPropertyInfo DimensionsInfo = {
        .identifier = "Dimensions",
        .name = "Dimensions",
        .description = "Determines whether the simulation runs in a 2D plane (2) or in a "
            "3D volume (3). Changing this value restarts the simulation.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 3,
            .minMax = { 2, 3 }
        }
    };

    constexpr DoubleListPropertyInfo AttractionInfo = {
        .identifier = "Attraction",
        .name = "Attraction",
        .description = "The attraction matrix, stored row by row, with "
            "NumberOfTypes x NumberOfTypes values. The value at index "
            "`i * NumberOfTypes + j` is how strongly particles of type `i` are attracted "
            "to particles of type `j`. Positive values attract and negative values "
            "repel, and the useful range is -1 to 1. Missing values are treated as 0.",
        .visibility = Visibility::AdvancedUser
    };

    constexpr FloatPropertyInfo InteractionRadiusInfo = {
        .identifier = "InteractionRadius",
        .name = "Interaction radius",
        .description = "The maximum distance at which two particles affect each other, "
            "relative to the simulation sphere which has a radius of 1.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 0.2f,
            .minMax = { 0.04f, 0.5f }
        }
    };

    constexpr FloatPropertyInfo BetaInfo = {
        .identifier = "Beta",
        .name = "Beta",
        .description = "The fraction of the interaction radius inside of which all "
            "particles repel each other, regardless of their types.",
        .visibility = Visibility::AdvancedUser,
        .defaults = {
            .value = 0.3f,
            .minMax = { 0.01f, 0.99f }
        }
    };

    constexpr FloatPropertyInfo ForceFactorInfo = {
        .identifier = "ForceFactor",
        .name = "Force factor",
        .description = "A multiplier that is applied to all forces between particles.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 10.f,
            .minMax = { 0.f, 100.f }
        }
    };

    constexpr FloatPropertyInfo FrictionHalfLifeInfo = {
        .identifier = "FrictionHalfLife",
        .name = "Friction half-life",
        .description = "The time, in simulation seconds, after which a particle has lost "
            "half of its velocity due to friction.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 0.04f,
            .minMax = { 0.001f, 1.f }
        }
    };

    constexpr FloatPropertyInfo TimeStepInfo = {
        .identifier = "TimeStep",
        .name = "Time step",
        .description = "The length, in simulation seconds, of a single simulation step. "
            "Smaller values make the simulation more accurate but slower.",
        .visibility = Visibility::AdvancedUser,
        .defaults = {
            .value = 0.02f,
            .minMax = { 0.001f, 0.1f }
        }
    };

    constexpr FloatPropertyInfo SimulationSpeedInfo = {
        .identifier = "SimulationSpeed",
        .name = "Simulation speed",
        .description = "The number of simulation seconds that pass per second of "
            "wall-clock time. The simulation pauses whenever the OpenSpace time is "
            "paused. It always runs forward, also when the OpenSpace time runs "
            "backwards, and jumps in time do not affect it. The particles move smoothly "
            "at any speed, as their drawn positions are interpolated between steps.",
        .visibility = Visibility::User,
        .defaults = {
            .value = 0.5f,
            .minMax = { 0.f, 4.f },
            .exponent = 2.f
        }
    };

    constexpr IntPropertyInfo MaxStepsPerFrameInfo = {
        .identifier = "MaxStepsPerFrame",
        .name = "Max steps per frame",
        .description = "The largest number of simulation steps that are run in a single "
            "frame. If more steps would be needed to keep up, the simulation slows down "
            "instead.",
        .visibility = Visibility::AdvancedUser,
        .defaults = {
            .value = 4,
            .minMax = { 1, 32 }
        }
    };

    constexpr FloatPropertyInfo ParticleSizeInfo = {
        .identifier = "ParticleSize",
        .name = "Particle size",
        .description = "The diameter of each particle, relative to the simulation "
            "sphere which has a radius of 1. The particles appear larger as the camera "
            "moves closer to them.",
        .visibility = Visibility::NoviceUser,
        .defaults = {
            .value = 0.01f,
            .minMax = { 0.0005f, 0.1f },
            .exponent = 2.f
        }
    };

    constexpr BoolPropertyInfo SphereShadingInfo = {
        .identifier = "SphereShading",
        .name = "Sphere shading",
        .description = "If enabled, the particles are lit and drawn as spheres, which "
            "makes it easier to judge their depth in 3D. If disabled, the particles are "
            "drawn as flat discs.",
        .visibility = Visibility::User,
        .defaults = {
            .value = true
        }
    };

    constexpr IntPropertyInfo SeedInfo = {
        .identifier = "Seed",
        .name = "Seed",
        .description = "The seed for the random number generator that is used for the "
            "initial particle positions and for random attraction matrices. Changing "
            "this value restarts the simulation.",
        .visibility = Visibility::AdvancedUser,
        .defaults = {
            .value = 1,
            .minMax = { 0, 1000000 }
        }
    };

    constexpr TriggerPropertyInfo RandomizeInfo = {
        .identifier = "Randomize",
        .name = "Randomize",
        .description = "Creates a new random attraction matrix. The particles keep their "
            "current positions.",
        .visibility = Visibility::NoviceUser
    };

    constexpr TriggerPropertyInfo ResetInfo = {
        .identifier = "Reset",
        .name = "Reset",
        .description = "Restarts the simulation with new particles at their initial "
            "positions.",
        .visibility = Visibility::NoviceUser
    };

    glm::ivec3 gridResolution(float interactionRadius, int dimensions) {
        // The grid cells must not be smaller than the interaction radius, so that all
        // interacting particles are found in the neighboring cells. The grid encloses
        // the sphere of radius 1, so it is 2 wide
        const int res = std::clamp(
            static_cast<int>(2.f / interactionRadius),
            1,
            MaxGridResolution
        );
        return glm::ivec3(res, res, dimensions == 3 ? res : 1);
    }

    std::unique_ptr<opengl::ProgramObject> buildComputeProgram(const std::string& name,
                                                       const std::filesystem::path& path)
    {
        auto program = std::make_unique<opengl::ProgramObject>(name);
        program->attachObject(std::make_unique<opengl::ShaderObject>(
            opengl::ShaderObject::ShaderType::Compute,
            path,
            name
        ));
        program->compileShaderObjects();
        program->linkProgramObject();
        return program;
    }

    // A GPU simulation of "Particle Life", where particles of different types attract or
    // repel each other based on an attraction matrix. Even simple rules lead to complex,
    // life-like structures that form, move, and break apart.
    //
    // The particles live inside a sphere of radius 1 around the origin of the scene graph
    // node's coordinate system, or in a disc of radius 1 in the xy-plane for a 2D
    // simulation. Particles that reach the surface bounce back inside. Use a scale
    // transform on the scene graph node to set the size of the sphere in the scene.
    //
    // The simulation runs forward whenever the OpenSpace time is running, at a rate set
    // by the `SimulationSpeed`, and stops when the time is paused.
    struct [[codegen::Dictionary(RenderableParticleLife)]] Parameters {
        std::optional<int> numberOfParticles
            [[codegen::Info(NumberOfParticlesInfo), codegen::greater(0)]];

        std::optional<int> numberOfTypes
            [[codegen::Info(NumberOfTypesInfo), codegen::inrange(1, 8)]];

        std::optional<int> dimensions
            [[codegen::Info(DimensionsInfo), codegen::inrange(2, 3)]];

        // If this value is not specified, a random matrix is created from the `Seed`
        std::optional<std::vector<double>> attraction [[codegen::Info(AttractionInfo)]];

        std::optional<float> interactionRadius
            [[codegen::Info(InteractionRadiusInfo), codegen::inrange(0.04f, 0.5f)]];

        std::optional<float> beta
            [[codegen::Info(BetaInfo), codegen::inrange(0.01f, 0.99f)]];

        std::optional<float> forceFactor
            [[codegen::Info(ForceFactorInfo), codegen::greaterequal(0.f)]];

        std::optional<float> frictionHalfLife
            [[codegen::Info(FrictionHalfLifeInfo), codegen::greater(0.f)]];

        std::optional<float> timeStep
            [[codegen::Info(TimeStepInfo), codegen::greater(0.f)]];

        std::optional<float> simulationSpeed
            [[codegen::Info(SimulationSpeedInfo), codegen::greaterequal(0.f)]];

        std::optional<int> maxStepsPerFrame
            [[codegen::Info(MaxStepsPerFrameInfo), codegen::greater(0)]];

        std::optional<float> particleSize
            [[codegen::Info(ParticleSizeInfo), codegen::greater(0.f)]];

        std::optional<bool> sphereShading [[codegen::Info(SphereShadingInfo)]];

        std::optional<int> seed [[codegen::Info(SeedInfo), codegen::greaterequal(0)]];
    };
} // namespace
#include "renderableparticlelife_codegen.cpp"

namespace openspace {

Documentation RenderableParticleLife::Documentation() {
    return codegen::doc<Parameters>(
        "particlelife_renderable_particlelife",
        Renderable::Documentation()
    );
}

RenderableParticleLife::RenderableParticleLife(const Dictionary& dictionary)
    : Renderable(dictionary)
    , _nParticles(NumberOfParticlesInfo)
    , _nTypes(NumberOfTypesInfo)
    , _dimensions(DimensionsInfo)
    , _attraction(AttractionInfo)
    , _interactionRadius(InteractionRadiusInfo)
    , _beta(BetaInfo)
    , _forceFactor(ForceFactorInfo)
    , _frictionHalfLife(FrictionHalfLifeInfo)
    , _timeStep(TimeStepInfo)
    , _simulationSpeed(SimulationSpeedInfo)
    , _maxStepsPerFrame(MaxStepsPerFrameInfo)
    , _particleSize(ParticleSizeInfo)
    , _sphereShading(SphereShadingInfo)
    , _seed(SeedInfo)
    , _randomize(RandomizeInfo)
    , _reset(ResetInfo)
{
    const Parameters p = codegen::bake<Parameters>(dictionary);

    _opacity.onChange([this]() { setRenderBinFromOpacity(); });
    addProperty(Fadeable::_opacity);

    _nParticles = p.numberOfParticles.value_or(_nParticles);
    _nParticles.onChange([this]() { _particlesAreDirty = true; });
    addProperty(_nParticles);

    _nTypes = p.numberOfTypes.value_or(_nTypes);
    _nTypes.onChange([this]() {
        randomizeAttraction();
        _particlesAreDirty = true;
    });
    addProperty(_nTypes);

    _dimensions = p.dimensions.value_or(_dimensions);
    _dimensions.onChange([this]() { _particlesAreDirty = true; });
    addProperty(_dimensions);

    _seed = p.seed.value_or(_seed);
    _seed.onChange([this]() { _particlesAreDirty = true; });
    addProperty(_seed);

    if (p.attraction.has_value()) {
        _attraction = *p.attraction;
    }
    else {
        randomizeAttraction();
    }
    addProperty(_attraction);

    _interactionRadius = p.interactionRadius.value_or(_interactionRadius);
    addProperty(_interactionRadius);

    _beta = p.beta.value_or(_beta);
    addProperty(_beta);

    _forceFactor = p.forceFactor.value_or(_forceFactor);
    addProperty(_forceFactor);

    _frictionHalfLife = p.frictionHalfLife.value_or(_frictionHalfLife);
    addProperty(_frictionHalfLife);

    _timeStep = p.timeStep.value_or(_timeStep);
    addProperty(_timeStep);

    _simulationSpeed = p.simulationSpeed.value_or(_simulationSpeed);
    addProperty(_simulationSpeed);

    _maxStepsPerFrame = p.maxStepsPerFrame.value_or(_maxStepsPerFrame);
    addProperty(_maxStepsPerFrame);

    _particleSize = p.particleSize.value_or(_particleSize);
    addProperty(_particleSize);

    _sphereShading = p.sphereShading.value_or(_sphereShading);
    addProperty(_sphereShading);

    _randomize.onChange([this]() {
        _nRandomizations++;
        randomizeAttraction();
    });
    addProperty(_randomize);

    _reset.onChange([this]() { _particlesAreDirty = true; });
    addProperty(_reset);
}

void RenderableParticleLife::initializeGL() {
    _binProgram = buildComputeProgram(
        "ParticleLifeBin",
        absPath("${MODULE_PARTICLELIFE}/shaders/bin_cs.glsl")
    );
    opengl::updateUniformLocations(*_binProgram, _uniformCacheBin);

    _scanProgram = buildComputeProgram(
        "ParticleLifeScan",
        absPath("${MODULE_PARTICLELIFE}/shaders/scan_cs.glsl")
    );
    opengl::updateUniformLocations(*_scanProgram, _uniformCacheScan);

    _scatterProgram = buildComputeProgram(
        "ParticleLifeScatter",
        absPath("${MODULE_PARTICLELIFE}/shaders/scatter_cs.glsl")
    );
    opengl::updateUniformLocations(*_scatterProgram, _uniformCacheScatter);

    _stepProgram = buildComputeProgram(
        "ParticleLifeStep",
        absPath("${MODULE_PARTICLELIFE}/shaders/step_cs.glsl")
    );
    opengl::updateUniformLocations(*_stepProgram, _uniformCacheStep);

    _renderProgram = global::renderEngine->buildRenderProgram(
        "ParticleLifeRender",
        absPath("${MODULE_PARTICLELIFE}/shaders/particles_vs.glsl"),
        absPath("${MODULE_PARTICLELIFE}/shaders/particles_fs.glsl")
    );
    opengl::updateUniformLocations(*_renderProgram, _uniformCacheRender);

    glCreateBuffers(2, _particleBuffers.data());
    glCreateBuffers(1, &_particleCellBuffer);
    glCreateBuffers(1, &_sortedIndexBuffer);

    // The cell buffers are allocated for the largest possible grid so that they never
    // have to be resized when the interaction radius changes
    constexpr GLsizeiptr CellBufferSize = static_cast<GLsizeiptr>(
        MaxGridResolution * MaxGridResolution * MaxGridResolution * sizeof(GLuint)
    );
    glCreateBuffers(1, &_cellCountBuffer);
    glNamedBufferStorage(_cellCountBuffer, CellBufferSize, nullptr, GL_NONE_BIT);
    glCreateBuffers(1, &_cellStartBuffer);
    glNamedBufferStorage(_cellStartBuffer, CellBufferSize, nullptr, GL_NONE_BIT);

    // The vertex shader reads the particles directly from the shader storage buffer, so
    // the vertex array object does not need any attributes
    glCreateVertexArrays(1, &_vao);

    _particlesAreDirty = true;
}

void RenderableParticleLife::deinitializeGL() {
    glDeleteVertexArrays(1, &_vao);
    _vao = 0;
    glDeleteBuffers(2, _particleBuffers.data());
    _particleBuffers = { 0, 0 };
    glDeleteBuffers(1, &_particleCellBuffer);
    _particleCellBuffer = 0;
    glDeleteBuffers(1, &_sortedIndexBuffer);
    _sortedIndexBuffer = 0;
    glDeleteBuffers(1, &_cellCountBuffer);
    _cellCountBuffer = 0;
    glDeleteBuffers(1, &_cellStartBuffer);
    _cellStartBuffer = 0;
    _nAllocatedParticles = 0;

    global::renderEngine->removeRenderProgram(_renderProgram.get());
    _renderProgram = nullptr;
    _stepProgram = nullptr;
    _scatterProgram = nullptr;
    _scanProgram = nullptr;
    _binProgram = nullptr;
}

void RenderableParticleLife::randomizeAttraction() {
    std::seed_seq seed = { static_cast<unsigned int>(_seed.value()), _nRandomizations };
    std::mt19937 rng = std::mt19937(seed);
    std::uniform_real_distribution<double> distribution =
        std::uniform_real_distribution<double>(-1.0, 1.0);

    const size_t nTypes = static_cast<size_t>(_nTypes.value());
    std::vector<double> attraction = std::vector<double>(nTypes * nTypes);
    for (double& a : attraction) {
        a = distribution(rng);
    }
    _attraction = std::move(attraction);
}

void RenderableParticleLife::initializeParticles() {
    const size_t nParticles = static_cast<size_t>(_nParticles.value());
    const size_t nTypes = static_cast<size_t>(_nTypes.value());
    const bool is3D = _dimensions == 3;

    std::mt19937 rng = std::mt19937(static_cast<unsigned int>(_seed.value()));
    std::uniform_real_distribution<float> distribution =
        std::uniform_real_distribution<float>(-1.f, 1.f);

    std::vector<Particle> particles = std::vector<Particle>(nParticles);
    for (size_t i = 0; i < nParticles; i++) {
        // Pick random points in the enclosing cube until one lies inside the sphere,
        // which spreads the particles evenly through the sphere (or disc in 2D). The
        // random numbers are drawn one by one, as the evaluation order of function
        // arguments is unspecified and would differ between compilers
        glm::vec3 position = glm::vec3(0.f);
        do {
            position.x = distribution(rng);
            position.y = distribution(rng);
            position.z = is3D ? distribution(rng) : 0.f;
        } while (glm::dot(position, position) > 1.f);

        particles[i] = {
            .position = glm::vec4(position, static_cast<float>(i % nTypes)),
            .velocity = glm::vec4(0.f)
        };
    }

    const GLsizeiptr particleSize =
        static_cast<GLsizeiptr>(nParticles * sizeof(Particle));
    for (const GLuint buffer : _particleBuffers) {
        glNamedBufferData(buffer, particleSize, particles.data(), GL_DYNAMIC_COPY);
    }
    glNamedBufferData(
        _particleCellBuffer,
        static_cast<GLsizeiptr>(nParticles * sizeof(glm::uvec2)),
        nullptr,
        GL_DYNAMIC_COPY
    );
    glNamedBufferData(
        _sortedIndexBuffer,
        static_cast<GLsizeiptr>(nParticles * sizeof(GLuint)),
        nullptr,
        GL_DYNAMIC_COPY
    );

    _nAllocatedParticles = static_cast<int>(nParticles);
    _currentBuffer = 0;
    _timeAccumulator = 0.0;
    _particlesAreDirty = false;
}

void RenderableParticleLife::rebuildDirtyPrograms() {
    if (_binProgram->isDirty()) [[unlikely]] {
        _binProgram->rebuildFromFile();
        opengl::updateUniformLocations(*_binProgram, _uniformCacheBin);
    }
    if (_scanProgram->isDirty()) [[unlikely]] {
        _scanProgram->rebuildFromFile();
        opengl::updateUniformLocations(*_scanProgram, _uniformCacheScan);
    }
    if (_scatterProgram->isDirty()) [[unlikely]] {
        _scatterProgram->rebuildFromFile();
        opengl::updateUniformLocations(*_scatterProgram, _uniformCacheScatter);
    }
    if (_stepProgram->isDirty()) [[unlikely]] {
        _stepProgram->rebuildFromFile();
        opengl::updateUniformLocations(*_stepProgram, _uniformCacheStep);
    }
    if (_renderProgram->isDirty()) [[unlikely]] {
        _renderProgram->rebuildFromFile();
        opengl::updateUniformLocations(*_renderProgram, _uniformCacheRender);
    }
}

void RenderableParticleLife::update(const UpdateData& data) {
    ZoneScoped;

    rebuildDirtyPrograms();

    if (_particlesAreDirty) [[unlikely]] {
        initializeParticles();
    }

    // The difference in simulation time divided by the simulation time increment gives
    // the wall-clock time of the last frame. Using the simulation time, rather than a
    // local clock, keeps all nodes of a cluster in step and pauses the simulation
    // together with the OpenSpace time. Negative values come from jumps back in time and
    // are ignored, as the simulation cannot run backwards
    const double deltaTime = global::timeManager->deltaTime();
    if (deltaTime != 0.0) {
        const double simulationTimeDiff =
            data.time.j2000Seconds() - data.previousFrameTime.j2000Seconds();
        const double frameTime = simulationTimeDiff / deltaTime;
        if (frameTime > 0.0) {
            _timeAccumulator += frameTime * _simulationSpeed.value();
        }
    }

    const double timeStep = _timeStep.value();
    int nSteps = 0;
    const int maxSteps = _maxStepsPerFrame;
    while (_timeAccumulator >= timeStep && nSteps < maxSteps) {
        step();
        _timeAccumulator -= timeStep;
        nSteps++;
    }

    if (nSteps == maxSteps) {
        // We could not keep up, so we drop the remaining time instead of building up an
        // ever growing backlog. This also handles large jumps forward in time. Keeping up
        // to one step of time draws the particles at the newest state instead of letting
        // the interpolation jump back to the previous one
        _timeAccumulator = std::min(_timeAccumulator, timeStep);
    }
}

void RenderableParticleLife::step() {
    ZoneScoped;

    const glm::ivec3 resolution = gridResolution(_interactionRadius, _dimensions);
    const GLuint nCells = static_cast<GLuint>(resolution.x * resolution.y * resolution.z);
    const GLuint nParticles = static_cast<GLuint>(_nAllocatedParticles);
    const GLuint nGroups = (nParticles + WorkGroupSize - 1) / WorkGroupSize;

    // The binding points have to match the ones in the compute shaders
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, _particleBuffers[_currentBuffer]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, _particleBuffers[1 - _currentBuffer]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, _cellCountBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, _cellStartBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, _particleCellBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, _sortedIndexBuffer);

    constexpr GLuint Zero = 0;
    glClearNamedBufferSubData(
        _cellCountBuffer,
        GL_R32UI,
        0,
        nCells * sizeof(GLuint),
        GL_RED_INTEGER,
        GL_UNSIGNED_INT,
        &Zero
    );

    // 1. Find the grid cell of each particle and count the particles in each cell
    _binProgram->activate();
    _binProgram->setUniform(_uniformCacheBin.nParticles, nParticles);
    _binProgram->setUniform(_uniformCacheBin.gridResolution, resolution);
    glDispatchCompute(nGroups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 2. Compute where each cell's particles start in the sorted index list
    _scanProgram->activate();
    _scanProgram->setUniform(_uniformCacheScan.nCells, nCells);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 3. Write the particle indices sorted by grid cell
    _scatterProgram->activate();
    _scatterProgram->setUniform(_uniformCacheScatter.nParticles, nParticles);
    glDispatchCompute(nGroups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 4. Compute the forces from the neighboring cells and move the particles
    const GLuint nTypes = static_cast<GLuint>(_nTypes.value());
    const std::vector<double> attraction = _attraction;
    std::vector<float> attractionData = std::vector<float>(MaxTypes * MaxTypes, 0.f);
    const size_t nValues = std::min<size_t>(attraction.size(), nTypes * nTypes);
    for (size_t i = 0; i < nValues; i++) {
        attractionData[i] = static_cast<float>(attraction[i]);
    }
    const float friction = std::pow(0.5f, _timeStep.value() / _frictionHalfLife.value());

    _stepProgram->activate();
    _stepProgram->setUniform(_uniformCacheStep.nParticles, nParticles);
    _stepProgram->setUniform(_uniformCacheStep.gridResolution, resolution);
    _stepProgram->setUniform(_uniformCacheStep.nTypes, nTypes);
    _stepProgram->setUniform(_uniformCacheStep.attraction, attractionData);
    _stepProgram->setUniform(_uniformCacheStep.interactionRadius, _interactionRadius);
    _stepProgram->setUniform(_uniformCacheStep.beta, _beta);
    _stepProgram->setUniform(_uniformCacheStep.forceFactor, _forceFactor);
    _stepProgram->setUniform(_uniformCacheStep.friction, friction);
    _stepProgram->setUniform(_uniformCacheStep.timeStep, _timeStep);
    _stepProgram->setUniform(_uniformCacheStep.dimensions, _dimensions);
    glDispatchCompute(nGroups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    _stepProgram->deactivate();

    _currentBuffer = 1 - _currentBuffer;
}

void RenderableParticleLife::render(const RenderData& data, RendererTasks&) {
    if (_nAllocatedParticles == 0) {
        return;
    }

    _renderProgram->activate();

    const glm::dmat4 modelViewTransform = calcModelViewTransform(data);
    _renderProgram->setUniform(
        _uniformCacheRender.modelViewTransform,
        glm::mat4(modelViewTransform)
    );
    _renderProgram->setUniform(
        _uniformCacheRender.projectionTransform,
        data.camera.projectionMatrix()
    );
    // The particle size is given in the units of the simulation sphere, so it has to be
    // scaled by the model transform to get the radius in view space
    const double modelScale = glm::length(glm::dvec3(modelViewTransform[0]));
    _renderProgram->setUniform(
        _uniformCacheRender.particleRadius,
        static_cast<float>(0.5 * _particleSize * modelScale)
    );
    std::array<GLint, 4> viewport = {};
    glGetIntegerv(GL_VIEWPORT, viewport.data());
    _renderProgram->setUniform(
        _uniformCacheRender.viewportHeight,
        static_cast<float>(viewport[3])
    );
    _renderProgram->setUniform(_uniformCacheRender.sphereShading, _sphereShading);
    _renderProgram->setUniform(
        _uniformCacheRender.nTypes,
        static_cast<GLuint>(_nTypes.value())
    );
    _renderProgram->setUniform(_uniformCacheRender.opacity, opacity());

    // The time that has accumulated since the last step, as a fraction of a step, is used
    // to interpolate between the previous and the current particle positions. Without
    // this the particles would stand still in frames in which no step was taken
    const float interpolation = static_cast<float>(
        std::clamp(_timeAccumulator / _timeStep.value(), 0.0, 1.0)
    );
    _renderProgram->setUniform(_uniformCacheRender.interpolation, interpolation);

    // After a step, the other buffer holds the particles from before that step
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, _particleBuffers[_currentBuffer]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, _particleBuffers[1 - _currentBuffer]);

    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnablei(GL_BLEND, 0);
    glEnable(GL_PROGRAM_POINT_SIZE);

    glBindVertexArray(_vao);
    glDrawArrays(GL_POINTS, 0, _nAllocatedParticles);
    glBindVertexArray(0);

    glDisable(GL_PROGRAM_POINT_SIZE);
    _renderProgram->deactivate();

    global::renderEngine->openglStateCache().resetBlendState();
}

} // namespace openspace
