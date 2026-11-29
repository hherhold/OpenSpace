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

#ifndef _PARTICLELIFE___COMMON___GLSL_
#define _PARTICLELIFE___COMMON___GLSL_

// The layout of a single particle, which has to match the `Particle` struct in
// renderableparticlelife.cpp. The type of the particle is stored in position.w
struct Particle {
  vec4 position;
  vec4 velocity;
};

// What happens to particles at the edge of the simulation box. These values have to match
// the `Boundary` enum in renderableparticlelife.cpp
const int BoundaryWrap = 0;
const int BoundaryBounce = 1;
const int BoundaryOpen = 2;

// Returns the 3D grid cell for a position in the simulation box, which extends from -1 to
// 1 along each axis. Positions outside of the box are assigned to the closest cell on its
// edge, which keeps all particles that are close to each other in neighboring cells
ivec3 gridCell(vec3 position, ivec3 gridResolution) {
  ivec3 cell = ivec3(floor((position + 1.0) * 0.5 * vec3(gridResolution)));
  return clamp(cell, ivec3(0), gridResolution - 1);
}

// Returns the linear index of a 3D grid cell
uint cellIndex(ivec3 cell, ivec3 gridResolution) {
  return uint((cell.z * gridResolution.y + cell.y) * gridResolution.x + cell.x);
}

#endif // _PARTICLELIFE___COMMON___GLSL_
