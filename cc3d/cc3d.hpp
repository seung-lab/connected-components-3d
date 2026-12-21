/*
 * Connected Components for 3D images. 
 * Implments a 3D variant of the two pass algorithim by
 * Rosenfeld and Pflatz augmented with Union-Find and a decision
 * tree influenced by the work of Wu et al.
 * 
 * Essentially, you raster scan, and every time you first encounter 
 * a foreground pixel, mark it with a new label if the pixels to its
 * top and left are background. If there is a preexisting label in its
 * neighborhood, use that label instead. Whenever you see that two labels
 * are adjacent, record that we should unify them in the next pass. This
 * equivalency table can be constructed in several ways, but we've choseen
 * to use Union-Find with full path compression.
 * 
 * We also use a decision tree that aims to minimize the number of expensive
 * unify operations and replaces them with simple label copies when valid.
 *
 * In the next pass, the pixels are relabeled using the equivalency table.
 * Union-Find (disjoint sets) establishes one label as the root label of a 
 * tree, and so the root is considered the representative label. Each pixel
 * is labeled with the representative label. The representative labels
 * are themselves remapped into an increasing consecutive sequence 
 * starting from one. 
 *
 * Author: William Silversmith
 * Affiliation: Seung Lab, Princeton University
 * Date: August 2018 - April 2024
 *
 * ----
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the Lesser GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * Lesser GNU General Public License for more details.
 *
 * You should have received a copy of the Lesser GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 * ----
 */

#ifndef CC3D_HPP
#define CC3D_HPP 

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cc3d {

static size_t _dummy_N;
static int64_t _dummy_row_start;
static int64_t _dummy_row_end;

// Run fn(0), fn(1), ..., fn(n-1), each on its own thread, and wait for all of them.
// Exceptions thrown by fn are rethrown here. n = 1 runs on the calling thread.
template <typename F>
void parallel_for(const int64_t n, const F &fn) {
  if (n == 1) {
    fn(0);
    return;
  }

  std::vector<std::future<void>> tasks;
  for (int64_t p = 0; p < n; p++) {
    tasks.push_back(std::async(std::launch::async, [&fn, p](){ fn(p); }));
  }
  for (auto &task : tasks) {
    task.get();
  }
}

template <typename T>
class DisjointSet {
public:
  T *ids;
  size_t length;

  DisjointSet () {
    length = 65536; // 2^16, some "reasonable" starting size
    ids = new T[length]();
  }

  DisjointSet (size_t len) {
    length = len;
    ids = new T[length]();
  }

  DisjointSet (const DisjointSet &cpy) {
    length = cpy.length;
    ids = new T[length]();

    for (int i = 0; i < length; i++) {
      ids[i] = cpy.ids[i];
    }
  }

  ~DisjointSet () {
    delete []ids;
  }

  T root (T n) {
    T i = ids[n];
    while (i != ids[i]) {
      ids[i] = ids[ids[i]]; // path compression
      i = ids[i];
    }

    return i;
  }

  bool find (T p, T q) {
    return root(p) == root(q);
  }

  void add(T p) {
    if (p >= length) {
      printf("Connected Components Error: Label %lli cannot be mapped to union-find array of length %lu.\n", static_cast<long long int>(p), length);
      throw std::runtime_error("maximum length exception");
    }

    if (ids[p] == 0) {
      ids[p] = p;
    }
  }

  void unify (T p, T q) {
    if (p == q) {
      return;
    }

    T i = root(p);
    T j = root(q);

    if (i == 0) {
      add(p);
      i = p;
    }

    if (j == 0) {
      add(q);
      j = q;
    }

    ids[i] = j;
  }

  void print() {
    int size = std::min(static_cast<int>(length), 15);
    for (int i = 0; i < size; i++) {
      printf("%d, ", ids[i]);
    }
    printf("\n");
  }

  // would be easy to write remove. 
  // Will be O(n).
};

// This is the original Wu et al decision tree but without
// any copy operations, only union find. We can decompose the problem
// into the z - 1 problem unified with the original 2D algorithm.
// If literally none of the Z - 1 are filled, we can use a faster version
// of this that uses copies.
template <typename T, typename OUT = uint32_t>
inline void unify2d(
    const int64_t loc, const T cur,
    const int64_t x, const int64_t y, 
    const int64_t sx, const int64_t sy, 
    const T* in_labels, const OUT* out_labels,
    DisjointSet<OUT> &equivalences  
  ) {

  if (y > 0 && cur == in_labels[loc - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc - sx]);
  }
  else if (x > 0 && cur == in_labels[loc - 1]) {
    equivalences.unify(out_labels[loc], out_labels[loc - 1]); 

    if (x < sx - 1 && y > 0 && cur == in_labels[loc + 1 - sx]) {
      equivalences.unify(out_labels[loc], out_labels[loc + 1 - sx]); 
    }
  }
  else if (x > 0 && y > 0 && cur == in_labels[loc - 1 - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc - 1 - sx]); 

    if (x < sx - 1 && y > 0 && cur == in_labels[loc + 1 - sx]) {
      equivalences.unify(out_labels[loc], out_labels[loc + 1 - sx]); 
    }
  }
  else if (x < sx - 1 && y > 0 && cur == in_labels[loc + 1 - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc + 1 - sx]);
  }
}

template <typename T, typename OUT = uint32_t>
inline void unify2d_ac(
    const int64_t loc, const T cur,
    const int64_t x, const int64_t y, 
    const int64_t sx, const int64_t sy, 
    const T* in_labels, const OUT* out_labels,
    DisjointSet<OUT> &equivalences  
  ) {

  if (x > 0 && y > 0 && cur == in_labels[loc - 1 - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc - 1 - sx]); 

    if (x < sx - 1 && y > 0 && cur == in_labels[loc + 1 - sx] && !(y > 1 && cur == in_labels[loc - sx - sx])) {
      equivalences.unify(out_labels[loc], out_labels[loc + 1 - sx]); 
    }
  }
  else if (x < sx - 1 && y > 0 && cur == in_labels[loc + 1 - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc + 1 - sx]);
  }
}

template <typename T, typename OUT = uint32_t>
inline void unify2d_rt(
    const int64_t loc, const T cur,
    const int64_t x, const int64_t y, 
    const int64_t sx, const int64_t sy, 
    const T* in_labels, const OUT* out_labels,
    DisjointSet<OUT> &equivalences  
  ) {

  if (x < sx - 1 && y > 0 && cur == in_labels[loc + 1 - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc + 1 - sx]);
  }
}

template <typename T, typename OUT = uint32_t>
inline void unify2d_lt(
    const int64_t loc, const T cur,
    const int64_t x, const int64_t y, 
    const int64_t sx, const int64_t sy, 
    const T* in_labels, const OUT* out_labels,
    DisjointSet<OUT> &equivalences  
  ) {

  if (x > 0 && cur == in_labels[loc - 1]) {
    equivalences.unify(out_labels[loc], out_labels[loc - 1]);
  }
  else if (x > 0 && y > 0 && cur == in_labels[loc - 1 - sx]) {
    equivalences.unify(out_labels[loc], out_labels[loc - 1 - sx]);
  }
}

// This is the second raster pass of the two pass algorithm family.
// The input array (output_labels) has been assigned provisional 
// labels and this resolves them into their final labels. We
// modify this pass to also ensure that the output labels are
// numbered from 1 sequentially.
template <typename OUT = uint32_t>
OUT* relabel(
    OUT* out_labels, const int64_t sx, const int64_t sy, const int64_t sz,
    const int64_t num_labels, DisjointSet<OUT> &equivalences,
    size_t &N, const uint32_t *runs,
    const std::vector<int64_t> &label_offsets = { 0 } // see slab_label_offsets
  ) {

  if (num_labels <= 1) {
    N = num_labels;
    return out_labels;
  }

  OUT label;
  std::unique_ptr<OUT[]> renumber(new OUT[num_labels + 1]());
  OUT next_label = 1;

  for (int64_t i = 1; i <= num_labels; i++) {
    label = equivalences.root(i);
    if (label == 0) { // unused label: skip to the end of this slab's range
      i = *std::lower_bound(label_offsets.begin(), label_offsets.end(), i);
      continue;
    }
    if (renumber[label] == 0) {
      renumber[label] = next_label;
      renumber[i] = next_label;
      next_label++;
    }
    else {
      renumber[i] = renumber[label];
    }
  }

  N = next_label - 1;
  if (N < static_cast<size_t>(num_labels)) {
    // Raster Scan 2: Write final labels based on equivalences
    const int64_t parallel = label_offsets.size();
    const OUT* final_labels = renumber.get();
    parallel_for(parallel, [&](const int64_t p) {
      for (int64_t row = sy * sz * p / parallel; row < sy * sz * (p + 1) / parallel; row++) {
        int64_t loc = sx * row + runs[row << 1];
        const int64_t loc_end = sx * row + runs[(row << 1) + 1];
        // Unrolled by hand because compilers can't tell that out_labels
        // and final_labels don't overlap. Much faster than the loop below.
        for (; loc + 4 <= loc_end; loc += 4) {
          OUT next[4];
          for (int i = 0; i < 4; i++) { next[i] = final_labels[out_labels[loc + i]]; }
          for (int i = 0; i < 4; i++) { out_labels[loc + i] = next[i]; }
        }
        for (; loc < loc_end; loc++) {
          out_labels[loc] = final_labels[out_labels[loc]];
        }
      }
    });
  }

  return out_labels;
}

template <typename T>
size_t estimate_provisional_label_count(
  T* in_labels, const int64_t sx, const int64_t voxels,
  int64_t &first_foreground_row = _dummy_row_start, 
  int64_t &last_foreground_row = _dummy_row_end,
  const int64_t parallel = 1
) {
  first_foreground_row = -1; // first row with any foreground
  last_foreground_row = -1; // last row with any foreground

  size_t count = 0; // number of transitions between labels

  if (parallel > 1 && voxels > sx) {
    const int64_t rows = voxels / sx;
    std::vector<size_t> counts(parallel);
    std::vector<int64_t> first(parallel), last(parallel);
    parallel_for(parallel, [&](const int64_t p) {
      const int64_t start = rows * p / parallel;
      const int64_t end = rows * (p + 1) / parallel;
      int64_t first_row, last_row; // locals avoid false sharing
      counts[p] = estimate_provisional_label_count(
        in_labels + start * sx, sx, (end - start) * sx, first_row, last_row
      );
      first[p] = start + first_row;
      last[p] = start + last_row;
    });

    for (int64_t p = 0; p < parallel; p++) {
      if (counts[p] > 0) {
        first_foreground_row = (count == 0) ? first[p] : first_foreground_row;
        last_foreground_row = last[p];
        count += counts[p];
      }
    }
    return count;
  }

  size_t row_count = 0; // per row

  for (int64_t row = 0, loc = 0; loc < voxels; loc += sx, row++) {
    row_count = (in_labels[loc] != 0);
    for (int64_t x = 1; x < sx; x++) {
      row_count += static_cast<size_t>(in_labels[loc + x] != in_labels[loc + x - 1] && in_labels[loc + x] != 0);
    }
    count += row_count;
    
    if (row_count) { // there is foreground
      if (first_foreground_row == -1) {
        first_foreground_row = row;
      }
      last_foreground_row = row;
    }
  }

  return count;
}

template <typename T>
uint32_t* compute_foreground_index(
  T* in_labels, const int64_t sx, const int64_t sy, const int64_t sz,
  const int64_t parallel = 1
) {
  const int64_t rows = sy * sz;
  uint32_t* runs = new uint32_t[2*sy*sz]();

  parallel_for(parallel, [=](const int64_t p) {
    for (int64_t row = rows * p / parallel; row < rows * (p + 1) / parallel; row++) {
      const int64_t loc = row * sx;
      size_t index = (row << 1);
      for (int64_t x = 0; x < sx; x++) {
        if (in_labels[loc + x]) {
            runs[index] = static_cast<uint32_t>(x);
            break;
        }
      }
      for (int64_t x = sx - 1; x >= runs[index]; x--) {
        if (in_labels[loc + x]) {
          runs[index+1] = static_cast<uint32_t>(x + 1);
          break;
        }
      }
    }
  });

  return runs;
}

// Multithreading divides the image along z into one slab per thread: slab p
// covers z in [sz * p / parallel, sz * (p+1) / parallel). Each is labeled as if it
// were an independent image and then stitched to its neighbor. No locks are
// needed as each slab has its own range of labels in the union-find array.

// Returns one offset per slab. Slab p uses labels starting from offsets[p] + 1.
template <typename T>
std::vector<int64_t> slab_label_offsets(
  T* in_labels, const int64_t sx, const int64_t sy, const int64_t sz,
  const size_t max_labels, int64_t parallel
) {
  parallel = std::min(parallel, sz);
  if (parallel <= 1) {
    return { 0 };
  }

  const int64_t sxy = sx * sy;
  std::vector<int64_t> offsets(parallel + 1);
  parallel_for(parallel, [&](const int64_t p) {
    const int64_t z = sz * p / parallel;
    int64_t first_row, last_row; // the default arguments are shared by all threads
    offsets[p+1] = estimate_provisional_label_count(
      in_labels + z * sxy, sx, (sz * (p+1) / parallel - z) * sxy, first_row, last_row
    );
  });
  for (int64_t p = 0; p < parallel; p++) {
    offsets[p+1] += offsets[p];
  }

  if (static_cast<size_t>(offsets.back()) > max_labels) {
    return { 0 }; // a single thread leaves no gaps, so it might still fit
  }
  offsets.pop_back();
  return offsets;
}

// Unify 6 or 26-connected labels across slab boundaries. Pairs of touching
// labels are collected in parallel, but unified by one thread.
template <typename T, typename OUT>
void stitch_slabs(
  T* in_labels, OUT* out_labels,
  const int64_t sx, const int64_t sy, const int64_t sz,
  const uint32_t *runs, DisjointSet<OUT> &equivalences,
  const int64_t parallel, const int64_t connectivity
) {
  const int64_t sxy = sx * sy;
  std::vector<std::vector<std::pair<OUT,OUT>>> pairs(parallel - 1);

  parallel_for(parallel - 1, [&](const int64_t p) {
    // Most pairs are repeats, so skip those in a small cache of recent pairs.
    // Labels start from 1, so the initial {0,0} never matches.
    std::vector<std::pair<OUT,OUT>> recent(4096);
    const auto add_pair = [&](const int64_t loc, const int64_t neighbor) {
      const std::pair<OUT,OUT> pair(out_labels[loc], out_labels[neighbor]);
      const uint64_t key = (static_cast<uint64_t>(pair.first) << 32) ^ pair.second;
      auto &slot = recent[(key * 0x9E3779B97F4A7C15ULL) >> 52]; // top 12 bits of hash
      if (slot != pair) {
        slot = pair;
        pairs[p].push_back(pair);
      }
    };

    const int64_t z = sz * (p+1) / parallel;
    for (int64_t y = 0; y < sy; y++) {
      const int64_t row = y + sy * z;
      for (int64_t x = runs[row << 1]; x < runs[(row << 1) + 1]; x++) {
        const int64_t loc = x + sx * row;
        const T cur = in_labels[loc];

        if (cur == 0) {
          continue;
        }
        else if (cur == in_labels[loc - sxy]) {
          // 6: the only neighbor. 26: the center of the 3x3 neighborhood touches
          // the other 8, so the previous slab already unified them.
          add_pair(loc, loc - sxy);
        }
        else if (connectivity == 26) {
          for (int64_t ny = std::max(y - 1, int64_t(0)); ny <= std::min(y + 1, sy - 1); ny++) {
            for (int64_t nx = std::max(x - 1, int64_t(0)); nx <= std::min(x + 1, sx - 1); nx++) {
              const int64_t neighbor = nx + sx * ny + sxy * (z - 1);
              if (cur == in_labels[neighbor]) {
                add_pair(loc, neighbor);
              }
            }
          }
        }
      }
    }
  });

  for (const auto &boundary : pairs) {
    for (const auto &pair : boundary) {
      equivalences.unify(pair.first, pair.second);
    }
  }
}

// First pass: assigns provisional labels greater than next_label
// and records equivalences. Returns the last label used.
template <typename T, typename OUT>
OUT first_pass_26(
    T* in_labels, OUT* out_labels,
    const int64_t sx, const int64_t sy, const int64_t sz,
    const uint32_t* runs, DisjointSet<OUT> &equivalences,
    OUT next_label
  ) {

  const int64_t sxy = sx * sy;

  /*
    Layout of forward pass mask (which faces backwards). 
    N is the current location.

    z = -1     z = 0
    A B C      J K L   y = -1 
    D E F      M N     y =  0
    G H I              y = +1
   -1 0 +1    -1 0   <-- x axis
  */

  // Z - 1
  const int64_t A = -1 - sx - sxy;
  const int64_t B = -sx - sxy;
  const int64_t C = +1 - sx - sxy;
  const int64_t D = -1 - sxy;
  const int64_t E = -sxy;
  const int64_t F = +1 - sxy;
  const int64_t G = -1 + sx - sxy;
  const int64_t H = +sx - sxy;
  const int64_t I = +1 + sx - sxy;

  // Current Z
  const int64_t J = -1 - sx;
  const int64_t K = -sx;
  const int64_t L = +1 - sx; 
  const int64_t M = -1;
  // N = 0;

  int64_t loc = 0;

  // Raster Scan 1: Set temporary labels and 
  // record equivalences in a disjoint set.
  int64_t row = 0;
  for (int64_t z = 0; z < sz; z++) {
    for (int64_t y = 0; y < sy; y++, row++) {
      const int64_t xstart = runs[row << 1];
      const int64_t xend = runs[(row << 1) + 1];

      for (int64_t x = xstart; x < xend; x++) {
        loc = x + sx * y + sxy * z;
        const T cur = in_labels[loc];

        if (cur == 0) {
          continue;
        }

        if (z > 0 && cur == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];
        }
        else if (y > 0 && cur == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];

          if (y < sy - 1 && z > 0 && cur == in_labels[loc + H]) {
            equivalences.unify(out_labels[loc], out_labels[loc + H]);
          }
          else if (x > 0 && y < sy - 1 && z > 0 && cur == in_labels[loc + G]) {
            equivalences.unify(out_labels[loc], out_labels[loc + G]);
            
            if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
              equivalences.unify(out_labels[loc], out_labels[loc + I]);
            }
          }
          else if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (z > 0 && y > 0 && cur == in_labels[loc + B]) {
          out_labels[loc] = out_labels[loc + B];

          if (y < sy - 1 && z > 0 && cur == in_labels[loc + H]) {
            equivalences.unify(out_labels[loc], out_labels[loc + H]);
          }
          else if (x > 0 && y < sy - 1 && z > 0 && cur == in_labels[loc + G]) {
            equivalences.unify(out_labels[loc], out_labels[loc + G]);
            
            if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
              equivalences.unify(out_labels[loc], out_labels[loc + I]);
            }
          }
          else if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (x > 0 && cur == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];

          if (x < sx - 1 && z > 0 && cur == in_labels[loc + F]) {
            equivalences.unify(out_labels[loc], out_labels[loc + F]);
          }
          else if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]);

            if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
              equivalences.unify(out_labels[loc], out_labels[loc + I]);
            }
          }
          else if (x < sx - 1 && y > 0 && z > 0 && cur == in_labels[loc + C]) {
            equivalences.unify(out_labels[loc], out_labels[loc + C]);

            if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
              equivalences.unify(out_labels[loc], out_labels[loc + I]);
            }
          }
          else if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (x > 0 && z > 0 && cur == in_labels[loc + D]) {
          out_labels[loc] = out_labels[loc + D];

          if (x < sx - 1 && z > 0 && cur == in_labels[loc + F]) {
            equivalences.unify(out_labels[loc], out_labels[loc + F]);
          }
          else if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]);

            if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
              equivalences.unify(out_labels[loc], out_labels[loc + I]);
            }
          }
          else if (x < sx - 1 && y > 0 && z > 0 && cur == in_labels[loc + C]) {
            equivalences.unify(out_labels[loc], out_labels[loc + C]);

            if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
              equivalences.unify(out_labels[loc], out_labels[loc + I]);
            }
          }
          else if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (y < sy - 1 && z > 0 && cur == in_labels[loc + H]) {
          out_labels[loc] = out_labels[loc + H];
          unify2d_ac<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);

          if (x > 0 && y > 0 && z > 0 && cur == in_labels[loc + A]) {
            equivalences.unify(out_labels[loc], out_labels[loc + A]);
          }
          if (x < sx - 1 && y > 0 && z > 0 && cur == in_labels[loc + C]) {
            equivalences.unify(out_labels[loc], out_labels[loc + C]);
          }
        }
        else if (x < sx - 1 && z > 0 && cur == in_labels[loc + F]) {
          out_labels[loc] = out_labels[loc + F];
          unify2d_lt<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);

          if (x > 0 && y > 0 && z > 0 && cur == in_labels[loc + A]) {
            equivalences.unify(out_labels[loc], out_labels[loc + A]);
          }
          if (x > 0 && y < sy - 1 && z > 0 && cur == in_labels[loc + G]) {
            equivalences.unify(out_labels[loc], out_labels[loc + G]);
          }
        }
        else if (x > 0 && y > 0 && z > 0 && cur == in_labels[loc + A]) {
          out_labels[loc] = out_labels[loc + A];
          unify2d_rt<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);

          if (x < sx - 1 && y > 0 && z > 0 && cur == in_labels[loc + C]) {
            equivalences.unify(out_labels[loc], out_labels[loc + C]);
          }
          if (x > 0 && y < sy - 1 && z > 0 && cur == in_labels[loc + G]) {
            equivalences.unify(out_labels[loc], out_labels[loc + G]);
          }      
          if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (x < sx - 1 && y > 0 && z > 0 && cur == in_labels[loc + C]) {
          out_labels[loc] = out_labels[loc + C];
          unify2d_lt<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);

          if (x > 0 && y < sy - 1 && z > 0 && cur == in_labels[loc + G]) {
            equivalences.unify(out_labels[loc], out_labels[loc + G]);
          }
          if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (x > 0 && y < sy - 1 && z > 0 && cur == in_labels[loc + G]) {
          out_labels[loc] = out_labels[loc + G];
          unify2d_ac<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);

          if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
            equivalences.unify(out_labels[loc], out_labels[loc + I]);
          }
        }
        else if (x < sx - 1 && y < sy - 1 && z > 0 && cur == in_labels[loc + I]) {
          out_labels[loc] = out_labels[loc + I];
          unify2d_ac<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);
        }
        // It's the original 2D problem now
        else if (y > 0 && cur == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];
        }
        else if (x > 0 && cur == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];

          if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]); 
          }
        }
        else if (x > 0 && y > 0 && cur == in_labels[loc + J]) {
          out_labels[loc] = out_labels[loc + J];

          if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]); 
          }
        }
        else if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
          out_labels[loc] = out_labels[loc + L];
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
        }
      }
    }
  }

  return next_label;
}

template <typename T, typename OUT = uint32_t>
OUT* connected_components3d_18(
    T* in_labels, 
    const int64_t sx, const int64_t sy, const int64_t sz,
    size_t max_labels, 
    OUT *out_labels = NULL, size_t &N = _dummy_N
  ) {

  const int64_t sxy = sx * sy;
  const int64_t voxels = sxy * sz;

  if (out_labels == NULL) {
    out_labels = new OUT[voxels]();
  }

  if (max_labels == 0) {
    return out_labels;
  }

  max_labels++; // corrects Cython estimation
  max_labels = std::min(max_labels, static_cast<size_t>(voxels) + 1); // + 1L for an array with no zeros
  max_labels = std::min(max_labels, static_cast<size_t>(std::numeric_limits<OUT>::max()));

  DisjointSet<OUT> equivalences(max_labels);

  const std::unique_ptr<uint32_t[]> runs(
    compute_foreground_index(in_labels, sx, sy, sz)
  );
     
  /*
    Layout of forward pass mask (which faces backwards). 
    N is the current location.

    z = -1     z = 0
    A B C      J K L   y = -1 
    D E F      M N     y =  0
    G H I              y = +1
   -1 0 +1    -1 0   <-- x axis
  */

  // Z - 1
  const int64_t B = -sx - sxy;
  const int64_t D = -1 - sxy;
  const int64_t E = -sxy;
  const int64_t F = +1 - sxy;
  const int64_t H = +sx - sxy;

  // Current Z
  const int64_t J = -1 - sx;
  const int64_t K = -sx;
  const int64_t L = +1 - sx; 
  const int64_t M = -1;
  // N = 0;

  OUT next_label = 0;
  int64_t loc = 0;
  int64_t row = 0;

  // Raster Scan 1: Set temporary labels and 
  // record equivalences in a disjoint set.
  for (int64_t z = 0; z < sz; z++) {
    for (int64_t y = 0; y < sy; y++, row++) {
      const int64_t xstart = runs[row << 1];
      const int64_t xend = runs[(row << 1) + 1];

      for (int64_t x = xstart; x < xend; x++) {
        loc = x + sx * (y + sy * z);
        const T cur = in_labels[loc];

        if (cur == 0) {
          continue;
        }

        if (z > 0 && cur == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];

          if (x > 0 && y > 0 && cur == in_labels[loc + J]) {
            equivalences.unify(out_labels[loc], out_labels[loc + J]);
          }
          if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]); 
          }
        }
        else if (y > 0 && z > 0 && cur == in_labels[loc + B]) {
          out_labels[loc] = out_labels[loc + B];

          if (x > 0 && cur == in_labels[loc + M]) {
            equivalences.unify(out_labels[loc], out_labels[loc + M]);
          }
          if (y < sy - 1 && z > 0 && cur == in_labels[loc + H]) {
            equivalences.unify(out_labels[loc], out_labels[loc + H]); 
          }
        }
        else if (x > 0 && z > 0 && cur == in_labels[loc + D]) {
          out_labels[loc] = out_labels[loc + D];

          if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]); 
          }
          else {
            if (y > 0 && cur == in_labels[loc + K]) {
              equivalences.unify(out_labels[loc], out_labels[loc + K]); 
            }
            if (x < sx - 1 && z > 0 && cur == in_labels[loc + F]) {
              equivalences.unify(out_labels[loc], out_labels[loc + F]); 
            }
          }
        }
        else if (x < sx - 1 && z > 0 && cur == in_labels[loc + F]) {
          out_labels[loc] = out_labels[loc + F];

          if (x > 0 && y > 0 && cur == in_labels[loc + J]) {
            equivalences.unify(out_labels[loc], out_labels[loc + J]);
          }
          else {
            if (x > 0 && cur == in_labels[loc + M]) {
              equivalences.unify(out_labels[loc], out_labels[loc + M]); 
            }
            if (y > 0 && cur == in_labels[loc + K]) {
              equivalences.unify(out_labels[loc], out_labels[loc + K]); 
            }            
          }
        }
        else if (y < sy - 1 && z > 0 && cur == in_labels[loc + H]) {
          out_labels[loc] = out_labels[loc + H];
          unify2d<T>(loc, cur, x, y, sx, sy, in_labels, out_labels, equivalences);
        }
        // It's the original 2D problem now
        else if (y > 0 && cur == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];
        }
        else if (x > 0 && cur == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];

          if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]); 
          }
        }
        else if (x > 0 && y > 0 && cur == in_labels[loc + J]) {
          out_labels[loc] = out_labels[loc + J];

          if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
            equivalences.unify(out_labels[loc], out_labels[loc + L]); 
          }
        }
        else if (x < sx - 1 && y > 0 && cur == in_labels[loc + L]) {
          out_labels[loc] = out_labels[loc + L];
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
        }
      }
    }
  }

  return relabel<OUT>(out_labels, sx, sy, sz, next_label, equivalences, N, runs.get());
}

// First pass: assigns provisional labels greater than next_label
// and records equivalences. Returns the last label used.
template <typename T, typename OUT>
OUT first_pass_6(
    T* in_labels, OUT* out_labels,
    const int64_t sx, const int64_t sy, const int64_t sz,
    const uint32_t* runs, DisjointSet<OUT> &equivalences,
    OUT next_label
  ) {

  const int64_t sxy = sx * sy;

  /*
    Layout of forward pass mask (which faces backwards). 
    N is the current location.

    z = -1     z = 0
    A B C      J K L   y = -1 
    D E F      M N     y =  0
    G H I              y = +1
   -1 0 +1    -1 0   <-- x axis
  */

  // Z - 1
  const int64_t B = -sx - sxy;
  const int64_t E = -sxy;
  const int64_t D = -1 - sxy;

  // Current Z
  const int64_t K = -sx;
  const int64_t M = -1;
  const int64_t J = -1 - sx;
  // N = 0;

  int64_t loc = 0;
  int64_t row = 0;

  // Raster Scan 1: Set temporary labels and 
  // record equivalences in a disjoint set.

  for (int64_t z = 0; z < sz; z++) {
    for (int64_t y = 0; y < sy; y++, row++) {
      const int64_t xstart = runs[row << 1];
      const int64_t xend = runs[(row << 1) + 1];

      loc = xstart + sx * (y + sy * z);
      const int64_t loc_end = loc + (xend - xstart);

      if (in_labels[loc] == 0) {
        goto BLACK;
      }
      else if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
        out_labels[loc] = out_labels[loc + K];

        if (z > 0 && in_labels[loc] == in_labels[loc + E] && in_labels[loc] != in_labels[loc + B]) {
          equivalences.unify(out_labels[loc], out_labels[loc + E]);
          goto SIMPLE;
        }
        goto SIMPLE_K;
      }
      else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
        out_labels[loc] = out_labels[loc + E];
        goto SIMPLE_E;
      }
      else {
        next_label++;
        out_labels[loc] = next_label;
        equivalences.add(out_labels[loc]);
        goto STANDARD;
      }

      STANDARD:
        loc++;
        if (loc >= loc_end) {
          continue;
        }

        if (in_labels[loc] == 0) {
          goto BLACK;
        }
        else if (in_labels[loc] == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];

          if (y > 0 && in_labels[loc] == in_labels[loc + K] && in_labels[loc] != in_labels[loc + J]) {
            equivalences.unify(out_labels[loc], out_labels[loc + K]); 
            if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
              if (in_labels[loc] != in_labels[loc + D] && in_labels[loc] != in_labels[loc + B]) {
                equivalences.unify(out_labels[loc], out_labels[loc + E]);
              }
              goto SIMPLE;
            }
            goto SIMPLE_K;
          }
          else if (z > 0 && in_labels[loc] == in_labels[loc + E] && in_labels[loc] != in_labels[loc + D]) {
            equivalences.unify(out_labels[loc], out_labels[loc + E]);
            goto SIMPLE_E;
          }
          goto STANDARD;
        }
        else if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];

          if (z > 0 && in_labels[loc] == in_labels[loc + E] && in_labels[loc] != in_labels[loc + B]) {
            equivalences.unify(out_labels[loc], out_labels[loc + E]);
            goto SIMPLE;
          }
          goto SIMPLE_K;
        }
        else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];
          goto SIMPLE_E;
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
          goto STANDARD;
        }

      SIMPLE:
        loc++;
        if (loc >= loc_end) {
          continue;
        }

        if (in_labels[loc] == 0) {
          goto BLACK;
        }
        else if (in_labels[loc] == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];
          if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
            if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
              goto SIMPLE;
            }
            goto SIMPLE_K;
          }
          else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
            goto SIMPLE_E;
          }
          goto STANDARD;
        }
        else if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];
          if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
            if (in_labels[loc] != in_labels[loc + B]) {
              equivalences.unify(out_labels[loc], out_labels[loc + E]);
            }
            goto SIMPLE;
          }
          goto SIMPLE_K;
        }
        else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];
          goto SIMPLE_E;
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
          goto STANDARD;
        }

      SIMPLE_E:
        loc++;
        if (loc >= loc_end) {
          continue;
        }

        if (in_labels[loc] == 0) {
          goto BLACK;
        }
        else if (in_labels[loc] == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];

          if (y > 0 && in_labels[loc] == in_labels[loc + K] && in_labels[loc] != in_labels[loc + J]) {
            equivalences.unify(out_labels[loc], out_labels[loc + K]); 
            goto SIMPLE_K;
          }
          goto STANDARD;
        }
        else if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];

          if (z > 0 && in_labels[loc] == in_labels[loc + E] && in_labels[loc] != in_labels[loc + B]) {
            equivalences.unify(out_labels[loc], out_labels[loc + E]);
            goto SIMPLE;
          }
          goto SIMPLE_K;
        }
        else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];
          goto SIMPLE_E;
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
          goto STANDARD;
        }

      SIMPLE_K:
        loc++;
        if (loc >= loc_end) {
          continue;
        }

        if (in_labels[loc] == 0) {
          goto BLACK;
        }
        else if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];

          if (z > 0 && in_labels[loc] == in_labels[loc + E]) { 
            if (in_labels[loc] != in_labels[loc + B]) {
              equivalences.unify(out_labels[loc], out_labels[loc + E]);
            }
            goto SIMPLE;
          }
          goto SIMPLE_K;
        }
        else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];

          if (in_labels[loc] == in_labels[loc + M]) {
            equivalences.unify(out_labels[loc], out_labels[loc + M]);
          }
          goto SIMPLE_E;
        }
        else if (in_labels[loc] == in_labels[loc + M]) {
          out_labels[loc] = out_labels[loc + M];
          goto STANDARD;
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
          goto STANDARD;
        }

      BLACK:
        loc++;
        if (loc >= loc_end) {
          continue;
        }

        if (in_labels[loc] == 0) {
          goto BLACK;
        }
        else if (y > 0 && in_labels[loc] == in_labels[loc + K]) {
          out_labels[loc] = out_labels[loc + K];

          if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
            if (in_labels[loc] != in_labels[loc + B]) {
              equivalences.unify(out_labels[loc], out_labels[loc + E]); 
            }
            goto SIMPLE;
          }
          goto SIMPLE_K;
        }
        else if (z > 0 && in_labels[loc] == in_labels[loc + E]) {
          out_labels[loc] = out_labels[loc + E];
          goto SIMPLE_E;
        }
        else {
          next_label++;
          out_labels[loc] = next_label;
          equivalences.add(out_labels[loc]);
          goto STANDARD;
        }
    }
  }

  return next_label;
}

// Shared by the 6 and 26-connected versions below.
template <typename T, typename OUT>
OUT* connected_components3d_slabs(
    T* in_labels, 
    const int64_t sx, const int64_t sy, const int64_t sz,
    size_t max_labels, OUT *out_labels, size_t &N,
    const int64_t connectivity, const bool periodic_boundary, int64_t parallel
  ) {

  const int64_t sxy = sx * sy;
  const int64_t voxels = sxy * sz;

  if (out_labels == NULL) {
    out_labels = new OUT[voxels]();
  }

  if (max_labels == 0) {
    return out_labels;
  }

  max_labels++; // corrects Cython estimation
  max_labels = std::min(max_labels, static_cast<size_t>(voxels) + 1); // + 1L for an array with no zeros
  max_labels = std::min(max_labels, static_cast<size_t>(std::numeric_limits<OUT>::max()));

  const std::vector<int64_t> offsets = slab_label_offsets(
    in_labels, sx, sy, sz, max_labels - 1, parallel
  );
  parallel = offsets.size();

  DisjointSet<OUT> equivalences(max_labels);

  const std::unique_ptr<uint32_t[]> runs(
    compute_foreground_index(in_labels, sx, sy, sz, parallel)
  );

  // Raster Scan 1: Set temporary labels and
  // record equivalences in a disjoint set.
  std::vector<OUT> last_label(parallel);
  parallel_for(parallel, [&](const int64_t p) {
    const int64_t z = sz * p / parallel;
    T* slab_in = in_labels + sxy * z;
    OUT* slab_out = out_labels + sxy * z;
    const int64_t slab_sz = sz * (p+1) / parallel - z;
    const uint32_t* slab_runs = runs.get() + 2 * sy * z;
    const OUT offset = static_cast<OUT>(offsets[p]);
    last_label[p] = (connectivity == 26) // direct calls: a function pointer was 2% slower
      ? first_pass_26<T, OUT>(slab_in, slab_out, sx, sy, slab_sz, slab_runs, equivalences, offset)
      : first_pass_6<T, OUT>(slab_in, slab_out, sx, sy, slab_sz, slab_runs, equivalences, offset);
  });

  stitch_slabs<T, OUT>(in_labels, out_labels, sx, sy, sz, runs.get(), equivalences, parallel, connectivity);

  if (periodic_boundary) {
    int64_t loc = 0;
    for (int64_t z = 0; z < sz; z++) {
      for (int64_t y = 0; y < sy; y++) {
        loc = sx * (y + sy * z);
        if (in_labels[loc] != 0 && in_labels[loc] == in_labels[loc + sx - 1]) {
          equivalences.unify(out_labels[loc], out_labels[loc + sx - 1]);
        }
      }
    }
    for (int64_t z = 0; z < sz; z++) {
      for (int64_t x = 0; x < sx; x++) {
        loc = x + sxy * z;
        if (in_labels[loc] != 0 && in_labels[loc] == in_labels[loc + sx * (sy - 1)]) {
          equivalences.unify(out_labels[loc], out_labels[loc + sx * (sy - 1)]);
        }
      }
    }
    for (int64_t y = 0; y < sy; y++) {
      for (int64_t x = 0; x < sx; x++) {
        loc = x + sx * y;
        if (in_labels[loc] != 0 && in_labels[loc] == in_labels[loc + sxy * (sz - 1)]) {
          equivalences.unify(out_labels[loc], out_labels[loc + sxy * (sz - 1)]);
        }
      }
    }
  }

  return relabel<OUT>(out_labels, sx, sy, sz, last_label.back(), equivalences, N, runs.get(), offsets);
}

template <typename T, typename OUT = uint32_t>
OUT* connected_components3d_26(
    T* in_labels, 
    const int64_t sx, const int64_t sy, const int64_t sz,
    size_t max_labels, OUT *out_labels = NULL, size_t &N = _dummy_N,
    int64_t parallel = 1
  ) {
  return connected_components3d_slabs<T, OUT>(
    in_labels, sx, sy, sz, max_labels, out_labels, N, 26, false, parallel
  );
}

template <typename T, typename OUT = uint32_t>
OUT* connected_components3d_6(
    T* in_labels, 
    const int64_t sx, const int64_t sy, const int64_t sz,
    size_t max_labels, 
    OUT *out_labels = NULL, size_t &N = _dummy_N,
    bool periodic_boundary = false, int64_t parallel = 1
  ) {
  return connected_components3d_slabs<T, OUT>(
    in_labels, sx, sy, sz, max_labels, out_labels, N, 6, periodic_boundary, parallel
  );
}

// Uses the "Spaghetti labeling" algorithm for 4-connected.
// As of June 2026, this is currently the most cutting edge single-threaded
// CPU algorithm available. Only 4 and 6 are really tractable to write by hand.
// One difference in this implementation from Bolelli's implementation in opencv
// is the use of the BLACK tree (COMPLEX and SIMPLE correspond to his cl_tree_1 and cl_tree_0).
// It's not clear if this is better or even.
// I wrote this based on the spaghetti idea then looked at OpenCV. It's remarkable
// how the structure is nearly identical after optimization. Bollelli is the champ.

// One possible direction for further improvement: 
// The spaghetti decision tree maximally avoids unify calls, but a significant amount
// of time is spent writing labels in the first pass. If that could be avoided without
// wasting time elsewhere, that could speed things up.

// F. Bolelli, S. Allegretti, L. Baraldi, and C. Grana, 
// "Spaghetti Labeling: Directed Acyclic Graphs for Block-Based Connected Components Labeling," 
// IEEE Transactions on Image Processing, vol. 29, pp. 1999–2012, 2020, 
// doi: 10.1109/TIP.2019.2946979.
template <typename T, typename OUT = uint32_t>
OUT* connected_components2d_4(
    T* in_labels, 
    const int64_t sx, const int64_t sy, 
    size_t max_labels, 
    OUT *out_labels = NULL, size_t &N = _dummy_N,
    const bool periodic_boundary = false
  ) {

  const int64_t voxels = sx * sy;

  if (out_labels == NULL) {
    out_labels = new OUT[voxels]();
  }

  if (max_labels == 0) {
    return out_labels;
  }

  max_labels++; // corrects Cython estimation
  max_labels = std::min(max_labels, static_cast<size_t>(voxels) + 1); // + 1L for an array with no zeros
  max_labels = std::min(max_labels, static_cast<size_t>(std::numeric_limits<OUT>::max()));

  DisjointSet<OUT> equivalences(max_labels);

  const std::unique_ptr<uint32_t[]> runs(
    compute_foreground_index(in_labels, sx, sy, /*sz=*/1)
  );
    
  /*
    Layout of forward pass mask. 
    A is the current location.
    D C 
    B A 
  */

  const int64_t A = 0;
  const int64_t B = -1;
  const int64_t C = -sx;
  const int64_t D = -1-sx;

  int64_t loc = 0;
  OUT next_label = 0;

  // Raster Scan 1: Set temporary labels and 
  // record equivalences in a disjoint set.

  int64_t xstart = runs[0];
  int64_t xend = runs[1];
  loc = xstart;

  for (int64_t x = xstart; x < xend; x++, loc++) {
    if (in_labels[loc] == 0) {
      continue;
    }
    else if (x > 0 && in_labels[loc] == in_labels[loc + B]) {
      out_labels[loc] = out_labels[loc + B];
    }
    else {
      next_label++;
      out_labels[loc] = next_label;
      equivalences.add(out_labels[loc]);
    }
  }

  for (int64_t y = 1; y < sy; y++) {
    xstart = runs[y << 1];
    xend = runs[(y << 1) + 1];
    loc = xstart + sx * y;
    int64_t x = xstart;

    if (in_labels[loc] == 0) {
      goto BACKGROUND;
    }
    else if (x > 0 && in_labels[loc] == in_labels[loc + B]) {
      out_labels[loc] = out_labels[loc + B];
      if (in_labels[loc] == in_labels[loc + C] && in_labels[loc] != in_labels[loc + D]) {
        equivalences.unify(out_labels[loc], out_labels[loc + C]);
        goto PHANTOM_PRESENT;
      }
      goto PHANTOM_ABSENT;
    }
    else if (in_labels[loc] == in_labels[loc + C]) {
      out_labels[loc] = out_labels[loc + C];
      goto PHANTOM_PRESENT;
    }
    else {
      next_label++;
      out_labels[loc] = next_label;
      equivalences.add(out_labels[loc]);
      goto PHANTOM_ABSENT;
    }

    PHANTOM_ABSENT:
      x++;
      loc++;
      if (x >= xend) {
        continue;
      }

      if (in_labels[loc] == 0) {
        goto BACKGROUND;
      }
      else if (in_labels[loc] == in_labels[loc + B]) {
        out_labels[loc] = out_labels[loc + B];
        if (in_labels[loc] == in_labels[loc + C] && in_labels[loc] != in_labels[loc + D]) {
          equivalences.unify(out_labels[loc], out_labels[loc + C]);
          goto PHANTOM_PRESENT;
        }
        goto PHANTOM_ABSENT;
      }
      else if (in_labels[loc] == in_labels[loc + C]) {
        out_labels[loc] = out_labels[loc + C];
        goto PHANTOM_PRESENT;
      }
      else {
        next_label++;
        out_labels[loc] = next_label;
        equivalences.add(out_labels[loc]);
        goto PHANTOM_ABSENT;
      }

    PHANTOM_PRESENT:
      x++;
      loc++;
      if (x >= xend) {
        continue;
      }

      if (in_labels[loc] == 0) {
        goto BACKGROUND;
      }
      else if (in_labels[loc] == in_labels[loc + C]) {
        out_labels[loc] = out_labels[loc + C];
        goto PHANTOM_PRESENT;
      }
      else if (in_labels[loc] == in_labels[loc + B]) {
        out_labels[loc] = out_labels[loc + B];
        goto PHANTOM_ABSENT;
      }
      else {
        next_label++;
        out_labels[loc] = next_label;
        equivalences.add(out_labels[loc]);
        goto PHANTOM_ABSENT;
      }

    BACKGROUND:
      x++;
      loc++;
      if (x >= xend) {
        continue;
      }

      if (in_labels[loc] == 0) {
        goto BACKGROUND;
      }
      else if (in_labels[loc] == in_labels[loc + C]) {
        out_labels[loc] = out_labels[loc + C];
        goto PHANTOM_PRESENT;
      }
      else {
        next_label++;
        out_labels[loc] = next_label;
        equivalences.add(out_labels[loc]);
        goto PHANTOM_ABSENT;
      }
  }

  if (periodic_boundary) {
    for (int64_t x = 0; x < sx; x++) {
      if (in_labels[x] != 0 && in_labels[x] == in_labels[x + sx * (sy - 1)]) {
        equivalences.unify(out_labels[x], out_labels[x + sx * (sy - 1)]);
      }
    }
    for (int64_t y = 0; y < sy; y++) {
      loc = sx * y;
      if (in_labels[loc] != 0 && in_labels[loc] == in_labels[loc + (sx - 1)]) {
        equivalences.unify(out_labels[loc], out_labels[loc + (sx - 1)]);
      }
    }
  }

  return relabel<OUT>(out_labels, sx, sy, /*sz=*/1, next_label, equivalences, N, runs.get());
}

// K. Wu, E. Otoo, K. Suzuki. "Two Strategies to Speed up Connected Component Labeling Algorithms". 
// Lawrence Berkely National Laboratory. LBNL-29102, 2005.
// This is the stripped down version of that decision tree algorithm.
// It seems to give up to about 1.18x improvement on some data. No improvement on binary
// vs 18 connected (from 3D).
template <typename T, typename OUT = uint32_t>
OUT* connected_components2d_8(
    T* in_labels, 
    const int64_t sx, const int64_t sy,
    size_t max_labels, 
    OUT *out_labels = NULL, size_t &N = _dummy_N,
    bool periodic_boundary = false
  ) {

  const int64_t voxels = sx * sy;

  if (out_labels == NULL) {
    out_labels = new OUT[voxels]();
  }

  if (max_labels == 0) {
    return out_labels;
  }

  max_labels++; // corrects Cython estimation
  max_labels = std::max(std::min(max_labels, static_cast<size_t>(voxels) + 1), static_cast<size_t>(1L)); // can't allocate 0 arrays
  max_labels = std::min(max_labels, static_cast<size_t>(std::numeric_limits<OUT>::max()));
  
  DisjointSet<OUT> equivalences(max_labels);

  const std::unique_ptr<uint32_t[]> runs(
    compute_foreground_index(in_labels, sx, sy, /*sz=*/1)
  );

  /*
    Layout of mask. We start from e.
      | p |
    a | b | c
    d | e |
  */

  const int64_t A = -1 - sx;
  const int64_t B = -sx;
  const int64_t C = +1 - sx;
  const int64_t D = -1;

  const int64_t P = -2 * sx;

  int64_t loc = 0;
  int64_t row = 0;
  OUT next_label = 0;

  // Raster Scan 1: Set temporary labels and 
  // record equivalences in a disjoint set.
  for (int64_t y = 0; y < sy; y++, row++) {
    const int64_t xstart = runs[row << 1];
    const int64_t xend = runs[(row << 1) + 1];

    for (int64_t x = xstart; x < xend; x++) {
      loc = x + sx * y;

      const T cur = in_labels[loc];

      if (cur == 0) {
        continue;
      }

      if (y > 0 && cur == in_labels[loc + B]) {
        out_labels[loc] = out_labels[loc + B];
      }
      else if (x > 0 && y > 0 && cur == in_labels[loc + A]) {
        out_labels[loc] = out_labels[loc + A];
        if (x < sx - 1 && y > 0 && cur == in_labels[loc + C] 
            && !(y > 1 && cur == in_labels[loc + P])) {

            equivalences.unify(out_labels[loc], out_labels[loc + C]);
        }
      }
      else if (x > 0 && cur == in_labels[loc + D]) {
        out_labels[loc] = out_labels[loc + D];
        if (x < sx - 1 && y > 0 && cur == in_labels[loc + C]) {
          equivalences.unify(out_labels[loc], out_labels[loc + C]);
        }
      }
      else if (x < sx - 1 && y > 0 && cur == in_labels[loc + C]) {
        out_labels[loc] = out_labels[loc + C];
      }
      else {
        next_label++;
        out_labels[loc] = next_label;
        equivalences.add(out_labels[loc]);      
      }
    }
  }

  if (periodic_boundary) {
    for (int64_t x = 0; x < sx; x++) {
      if (in_labels[x] == 0) {
        continue;
      }

      if (x > 0 && in_labels[x] == in_labels[x - 1 + sx * (sy - 1)]) {
        equivalences.unify(out_labels[x], out_labels[x - 1 + sx * (sy - 1)]);
      }
      if (in_labels[x] == in_labels[x + sx * (sy - 1)]) {
        equivalences.unify(out_labels[x], out_labels[x + sx * (sy - 1)]);
      }
      if (x < sx - 1 && in_labels[x] == in_labels[x + 1 + sx * (sy - 1)]) {
        equivalences.unify(out_labels[x], out_labels[x + 1 + sx * (sy - 1)]);
      }
    }

    if (in_labels[0] == in_labels[voxels - 1]) {
      equivalences.unify(out_labels[0], out_labels[voxels - 1]);
    }
    if (in_labels[sx - 1] == in_labels[sx * (sy - 1)]) {
      equivalences.unify(out_labels[sx - 1], out_labels[sx * (sy - 1)]);
    }

    for (int64_t y = 0; y < sy; y++) {
      loc = sx * y;

      if (in_labels[loc] == 0) {
        continue;
      }

      if (in_labels[loc] == in_labels[loc + (sx - 1)]) {
        equivalences.unify(out_labels[loc], out_labels[loc + (sx - 1)]);
      }
      if (y > 0 && in_labels[loc] == in_labels[loc + (sx - 1) - sx]) {
        equivalences.unify(out_labels[loc], out_labels[loc + (sx - 1) - sx]);
      }
      if (y < sy - 1 && in_labels[loc] == in_labels[loc + (sx - 1) + sx]) {
        equivalences.unify(out_labels[loc], out_labels[loc + (sx - 1) + sx]);
      }
    }
  }

  return relabel<OUT>(out_labels, sx, sy, /*sz=*/1, next_label, equivalences, N, runs.get());
}

template <typename T, typename OUT = uint32_t>
OUT* connected_components3d(
    T* in_labels, 
    const int64_t sx, const int64_t sy, const int64_t sz,
    size_t max_labels, const int64_t connectivity,
    OUT *out_labels = NULL, size_t &N = _dummy_N, 
    bool periodic_boundary = false,
    const int64_t parallel = 1
  ) {

  if (parallel > 1 && connectivity != 26 && connectivity != 6) {
    throw std::runtime_error("parallel is only supported for 6 and 26-connected images.");
  }

  if (connectivity == 26) {
    return connected_components3d_26<T, OUT>(
      in_labels, sx, sy, sz, 
      max_labels, out_labels, N, parallel
    );
  }
  else if (connectivity == 18) {
    return connected_components3d_18<T, OUT>(
      in_labels, sx, sy, sz, 
      max_labels, out_labels, N
    );
  }
  else if (connectivity == 6) {
    return connected_components3d_6<T, OUT>(
      in_labels, sx, sy, sz, 
      max_labels, out_labels, N, periodic_boundary, parallel
    );
  }
  else if (connectivity == 8) {
    if (sz != 1) {
      throw std::runtime_error("sz must be 1 for 2D connectivities.");
    }
    return connected_components2d_8<T,OUT>(
      in_labels, sx, sy,
      max_labels, out_labels, N, periodic_boundary
    );
  }
  else if (connectivity == 4) {
    if (sz != 1) {
      throw std::runtime_error("sz must be 1 for 2D connectivities.");
    }
    return connected_components2d_4<T, OUT>(
      in_labels, sx, sy, 
      max_labels, out_labels, N, periodic_boundary
    );
  }
  else {
    throw std::runtime_error("Only 4 and 8 2D and 6, 18, and 26 3D connectivities are supported.");
  }
}

template <typename T, typename OUT = uint32_t>
OUT* connected_components3d(
    T* in_labels, 
    const int64_t sx, const int64_t sy, const int64_t sz,
    const int64_t connectivity=26, size_t &N = _dummy_N,
    const bool periodic_boundary = false, const int64_t parallel = 1
  ) {
  const size_t voxels = sx * sy * sz;
  size_t max_labels = std::min(
    estimate_provisional_label_count(
      in_labels, sx, voxels, _dummy_row_start, _dummy_row_end, parallel
    ),
    voxels
  );
  return connected_components3d<T, OUT>(
    in_labels, sx, sy, sz, 
    max_labels, connectivity, 
    NULL, N, periodic_boundary, parallel
  );
}

};



#endif
