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

// Computes the exclusive prefix sum of the cell counts, which is the index of the first
// particle of each cell in the sorted index list. This runs as a single work group where
// each invocation sums up a contiguous chunk of cells

const uint WorkGroupSize = 1024;

layout(local_size_x = WorkGroupSize) in;

layout(std430, binding = 2) readonly buffer CellCounts {
  uint cellCount[];
};

layout(std430, binding = 3) writeonly buffer CellStarts {
  uint cellStart[];
};

uniform uint nCells;

shared uint partialSums[WorkGroupSize];


void main() {
  uint t = gl_LocalInvocationID.x;
  uint chunkSize = (nCells + WorkGroupSize - 1u) / WorkGroupSize;
  uint begin = min(t * chunkSize, nCells);
  uint end = min(begin + chunkSize, nCells);

  uint sum = 0u;
  for (uint c = begin; c < end; c++) {
    sum += cellCount[c];
  }
  partialSums[t] = sum;
  barrier();

  // Inclusive scan of the partial sums across the work group
  for (uint stride = 1u; stride < WorkGroupSize; stride *= 2u) {
    uint value = t >= stride ? partialSums[t - stride] : 0u;
    barrier();
    partialSums[t] += value;
    barrier();
  }

  uint running = partialSums[t] - sum;
  for (uint c = begin; c < end; c++) {
    cellStart[c] = running;
    running += cellCount[c];
  }
}
