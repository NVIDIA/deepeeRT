// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file WideBVH.h A 4-wide BVH with double-precision child boxes,
    collapsed (on the GPU) from a cuBQL BinaryBVH. Compared to the
    binary BVH this halves the number of (dependent, latency-bound)
    traversal steps and gives each step four independent slab tests'
    worth of ILP. */

#pragma once

#include "dprt/cuBQL/CuBQLBackend.h"

namespace dprt {
  namespace cubql_cuda {

    enum { WIDE_BVH_WIDTH = 4 };

    /*! one 4-wide node; child boxes in SoA layout so a traversal step
        can load each ray's near and far planes (selected by the
        signs of the ray direction) directly, without any selects */
    typedef impl_scalar_t wide_plane_t;
    struct CUBQL_ALIGN(128) WideNode {
      /*! planes[0][axis][child] = lower, planes[1][axis][child] =
          upper; unused child slots have an inverted (+inf,-inf) box
          that no ray can ever hit */
      wide_plane_t planes[2][3][WIDE_BVH_WIDTH];
      /*! for inner children (count == 0): index of child wide node;
          for leaves (count > 0): index of first triangle in the
          leaf-ordered triangle arrays (or, in an instance-level
          BVH, the instance ID) */
      uint32_t offset[WIDE_BVH_WIDTH];
      uint32_t count[WIDE_BVH_WIDTH];
      /*! (pads the node to 256 bytes = two cache lines) */
      uint32_t pad[8];
    };

    /*! a wide BVH; node 0 is the root */
    struct WideBVH {
      WideNode *nodes    = 0;
      uint32_t  numNodes = 0;
    };

    /*! collapses a binary cuBQL BVH into a 4-wide one (on the device,
        level by level, greedily opening the child with the largest
        surface area). If 'primIDs' is non-null, leaf offsets get
        resolved through it (for instance-level BVHs, which must have
        been built with one prim per leaf); else leaf offsets are kept
        as they are (for triangle BVHs whose leaves index leaf-ordered
        triangle arrays) */
    WideBVH collapseToWide(const impl_bvh_t &bvh, bool resolvePrimIDs);


    void freeWide(WideBVH &wide);

  }
}
