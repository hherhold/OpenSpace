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

// Finds the grid cell of each particle and counts how many particles are in each cell.
// The position of the particle within its cell is stored for the scatter pass

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer ParticlesIn {
  Particle particles[];
};

layout(std430, binding = 2) buffer CellCounts {
  uint cellCount[];
};

layout(std430, binding = 4) writeonly buffer ParticleCells {
  uvec2 particleCell[];
};

uniform uint nParticles;
uniform ivec3 gridResolution;


void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= nParticles) {
    return;
  }

  ivec3 cell = gridCell(particles[i].position.xyz, gridResolution);
  uint index = cellIndex(cell, gridResolution);
  uint offset = atomicAdd(cellCount[index], 1u);
  particleCell[i] = uvec2(index, offset);
}
