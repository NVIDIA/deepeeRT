// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file Trace.h Device-side data layouts shared by the BVH builders
    and trace kernels: leaf-ordered triangle arrays (so a leaf's
    triangles can be fetched with a single, contiguous, non-dependent
    load instead of primIDs->primRefs->meshes->indices->vertices), and
    the per-triangle data that is only needed once a hit is
    accepted */

#pragma once

#include "dprt/cuBQL/CuBQLBackend.h"
#include "dprt/cuBQL/WideBVH.h"

namespace dprt {
  namespace cubql_cuda {

    /*! the three vertices of a triangle, stored in BVH leaf order */
    struct TriVerts {
      impl_vec_t a, b, c;
    };

    /*! what a hit needs to report about a triangle; only read once
        an intersection got accepted */
    struct TriMeta {
      /*! prim index within its mesh */
      int32_t  primID;
      /*! instance this triangle belongs to (only used in
          'flattened' models, where all instances have been merged
          into a single BVH; -1 otherwise) */
      int32_t  instID;
      /*! the mesh's user data */
      uint64_t userData;
      /*! the triangle's index in its group's input (meshes in order,
          triangles in order); depends on the input only, so it can
          decide exact-distance ties deterministically */
      uint32_t refID;
    };

    /*! device-side handle to a triangle BVH whose leaves directly
        index into leaf-ordered triangle arrays (ie, a leaf with
        (offset,count) covers tris[offset..offset+count-1]) */
    struct TriBVH {
      const typename impl_bvh_t::Node *nodes;
      const TriVerts                  *tris;
      const TriMeta                   *meta;
      /*! the same bvh, collapsed to 4-wide nodes (same leaves) */
      const WideNode                  *wideNodes;
    };

  }
}
