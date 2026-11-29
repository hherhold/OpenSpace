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
#include "powerscaling/powerscaling_vs.glsl"

layout(std430, binding = 0) readonly buffer Particles {
  Particle particles[];
};

layout(std430, binding = 1) readonly buffer PreviousParticles {
  Particle previousParticles[];
};

out Data {
  vec4 positionViewSpace;
  vec3 color;
  float screenSpaceDepth;
} out_data;

uniform mat4 modelViewTransform;
uniform mat4 projectionTransform;
uniform float particleRadius;
uniform float viewportHeight;
uniform uint nTypes;
// How far between the previous (0) and the current (1) step the particles are drawn
uniform float interpolation;
uniform int boundary;

// Upper limit for the point size to avoid huge points when the camera is very close
const float MaxPointSize = 512.0;


vec3 hsvToRgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
  return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

void main() {
  // There are no vertex attributes, the particle is looked up by the vertex index
  Particle particle = particles[gl_VertexID];

  vec3 previous = previousParticles[gl_VertexID].position.xyz;
  vec3 position = mix(previous, particle.position.xyz, interpolation);
  if (boundary == BoundaryWrap) {
    // Interpolate along the shortest path in the periodic box, so that particles that
    // wrapped around in the last step do not sweep across the whole box
    vec3 delta = particle.position.xyz - previous;
    delta -= 2.0 * round(delta * 0.5);
    position = mod(previous + interpolation * delta + 1.0, 2.0) - 1.0;
  }

  vec4 positionViewSpace = modelViewTransform * vec4(position, 1.0);
  gl_Position = z_normalization(projectionTransform * positionViewSpace);
  // Size the point so that it covers the projected diameter of the particle. The
  // projection matrix maps view space to [-1, 1], which spans the viewport height
  float diameterPixels =
    particleRadius * projectionTransform[1][1] * viewportHeight / gl_Position.w;
  gl_PointSize = clamp(diameterPixels, 1.0, MaxPointSize);

  out_data.positionViewSpace = positionViewSpace;
  out_data.screenSpaceDepth = gl_Position.w;
  // Spread the types evenly around the color wheel
  float hue = particle.position.w / float(nTypes);
  out_data.color = hsvToRgb(vec3(hue, 0.75, 1.0));
}
