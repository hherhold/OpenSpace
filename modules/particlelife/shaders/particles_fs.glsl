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

#include "fragment.glsl"

in Data {
  vec4 positionViewSpace;
  vec3 color;
  float screenSpaceDepth;
} in_data;

uniform float particleRadius;
uniform bool sphereShading;
uniform float opacity;

// The light comes from the upper right, slightly in front of the camera
const vec3 LightDirection = normalize(vec3(0.4, 0.6, 1.0));
const float Ambient = 0.25;
const float SpecularStrength = 0.35;
const float Shininess = 32.0;


Fragment getFragment() {
  // Turn the square point sprite into a disc. The point coordinate starts in the upper
  // left corner, so y is flipped to make it point up like in view space
  vec2 coord = gl_PointCoord * 2.0 - 1.0;
  coord.y = -coord.y;
  float r2 = dot(coord, coord);
  if (r2 > 1.0) {
    discard;
  }

  Fragment frag;
  frag.color.a = opacity;
  frag.gNormal = vec4(0.0, 0.0, 0.0, 1.0);

  if (sphereShading) {
    // The view space normal of the sphere's front surface at this pixel
    vec3 normal = vec3(coord, sqrt(1.0 - r2));

    float diffuse = max(dot(normal, LightDirection), 0.0);
    vec3 halfway = normalize(LightDirection + vec3(0.0, 0.0, 1.0));
    float specular = pow(max(dot(normal, halfway), 0.0), Shininess);
    frag.color.rgb =
      in_data.color * (Ambient + (1.0 - Ambient) * diffuse) + SpecularStrength * specular;

    // Move the depth from the center to the surface of the sphere, so that spheres that
    // intersect each other are drawn correctly
    float offset = normal.z * particleRadius;
    frag.depth = in_data.screenSpaceDepth - offset;
    frag.gPosition = in_data.positionViewSpace + vec4(0.0, 0.0, offset, 0.0);
  }
  else {
    frag.color.rgb = in_data.color;
    frag.depth = in_data.screenSpaceDepth;
    frag.gPosition = in_data.positionViewSpace;
  }

  return frag;
}
