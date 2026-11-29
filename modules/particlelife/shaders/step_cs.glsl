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

#version __CONTEXT__

#include "common.glsl"

// Computes the force on each particle from all particles in the neighboring grid cells
// and moves the particle by one time step. If the boundary wraps around, the simulation
// box is periodic and distances are measured to the closest periodic image of the other
// particle

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer ParticlesIn {
  Particle particlesIn[];
};

layout(std430, binding = 1) writeonly buffer ParticlesOut {
  Particle particlesOut[];
};

layout(std430, binding = 2) readonly buffer CellCounts {
  uint cellCount[];
};

layout(std430, binding = 3) readonly buffer CellStarts {
  uint cellStart[];
};

layout(std430, binding = 5) readonly buffer SortedIndices {
  uint sortedIndex[];
};

uniform uint nParticles;
uniform ivec3 gridResolution;
uniform uint nTypes;
// The size has to match `MaxTypes * MaxTypes` in renderableparticlelife.cpp
uniform float attraction[64];
uniform float interactionRadius;
uniform float beta;
uniform float forceFactor;
uniform float friction;
uniform float timeStep;
uniform int dimensions;
uniform int boundary;


// The force between two particles at the relative distance `r` (in units of the
// interaction radius). Close particles always repel each other, while further away
// particles attract or repel each other based on the attraction value `a`
float force(float r, float a) {
  if (r < beta) {
    return r / beta - 1.0;
  }
  else if (r < 1.0) {
    return a * (1.0 - abs(2.0 * r - 1.0 - beta) / (1.0 - beta));
  }
  else {
    return 0.0;
  }
}

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= nParticles) {
    return;
  }

  Particle self = particlesIn[i];
  vec3 position = self.position.xyz;
  uint type = uint(self.position.w);
  ivec3 cell = gridCell(position, gridResolution);
  int zRange = dimensions == 3 ? 1 : 0;

  vec3 totalForce = vec3(0.0);
  for (int dz = -zRange; dz <= zRange; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        ivec3 neighbor = cell + ivec3(dx, dy, dz);
        if (boundary == BoundaryWrap) {
          neighbor = (neighbor + gridResolution) % gridResolution;
        }
        else if (any(lessThan(neighbor, ivec3(0))) ||
                 any(greaterThanEqual(neighbor, gridResolution)))
        {
          continue;
        }
        uint index = cellIndex(neighbor, gridResolution);
        uint begin = cellStart[index];
        uint end = begin + cellCount[index];
        for (uint k = begin; k < end; k++) {
          uint j = sortedIndex[k];
          if (j == i) {
            continue;
          }

          vec4 other = particlesIn[j].position;
          vec3 delta = other.xyz - position;
          if (boundary == BoundaryWrap) {
            // Wrap around to the closest periodic image; the box is 2 wide
            delta -= 2.0 * round(delta * 0.5);
          }
          float dist = length(delta);
          if (dist > 0.0 && dist < interactionRadius) {
            float a = attraction[type * nTypes + uint(other.w)];
            totalForce += delta / dist * force(dist / interactionRadius, a);
          }
        }
      }
    }
  }
  totalForce *= interactionRadius * forceFactor;

  vec3 velocity = self.velocity.xyz * friction + totalForce * timeStep;
  if (dimensions != 3) {
    velocity.z = 0.0;
  }
  position += velocity * timeStep;
  if (boundary == BoundaryWrap) {
    position = mod(position + 1.0, 2.0) - 1.0;
  }
  else if (boundary == BoundaryBounce) {
    // Mirror particles that left the box back inside and point their velocity inwards
    // along the axes on which they left
    bvec3 isOutside = greaterThan(abs(position), vec3(1.0));
    vec3 side = sign(position);
    position = mix(position, side * clamp(2.0 - abs(position), 0.0, 1.0), isOutside);
    velocity = mix(velocity, -side * abs(velocity), isOutside);
  }

  particlesOut[i] = Particle(vec4(position, self.position.w), vec4(velocity, 0.0));
}
