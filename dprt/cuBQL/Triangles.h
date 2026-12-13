// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dprt/cuBQL/CuBQLBackend.h"
#include "dprt/Triangles.h"
#include "dprt/cuBQL/Trace.h"

namespace dprt {
  namespace cubql_cuda {

    /*! a single triangle mesh; can be created over pointes that are
        either on host or device, but which definitively stores
        vertices on the device */
    struct TriangleMesh : public dprt::TriangleMesh {
      struct DD {
        inline __cubql_both impl_triangle_t getTriangle(uint32_t primID,
                                                        bool dbg) const;
        
        const impl_vec_t *vertices;
        const vec3i      *indices;
        uint64_t userData;
      };

      TriangleMesh(Context         *context,
                   uint64_t         userData,
                   const vec3d     *vertexArray,
                   int              vertexCount,
                   const vec3i     *indexArray,
                   int              indexCount);
      
      DD getDD() const
      { return { vertices.elements, indices.elements, userData }; }
    
      AutoUploadArray<impl_vec_t,vec3d> vertices;
      AutoUploadArray<vec3i,vec3i> indices;
    };

    
    /*! a group/acceleration structure over one or more triangle meshes */
    struct TrianglesGroup : public dprt::TrianglesGroup {
      /*! device data for a cubql group over one or more triangle
          meshes */
      struct DD {
        /*! return the triangle specified by the given primref */
        inline __cubql_both DD() = default;
        inline __cubql_both impl_triangle_t getTriangle(PrimRef prim, bool dbg=false) const;
        
        TriangleMesh::DD *meshes;
        PrimRef          *primRefs;
        impl_bvh_t        bvh;
        /*! the same bvh, with leaves indexing leaf-ordered triangle
            arrays */
        TriBVH            triBVH;
      };
      
      TrianglesGroup(Context *context,
                     const std::vector<dprt::TriangleMesh *> &geoms);
      ~TrianglesGroup() override;


      DD getDD() const
      {
        DD dd;
        dd.meshes = d_meshDDs;
        dd.primRefs = d_primRefs;
        dd.bvh = bvh;
        dd.triBVH = { bvh.nodes, d_tris, d_triMeta, wideBVH.nodes };
        return dd;
      }
      
      impl_bvh_t        bvh;
      TriangleMesh::DD *d_meshDDs;
      PrimRef          *d_primRefs;
      /*! host-side copies of the meshes' device data, and their
          prim counts (used to build 'flattened' models) */
      std::vector<TriangleMesh::DD> h_meshDDs;
      std::vector<int>              h_meshPrimCounts;
      /*! leaf-ordered triangles and their hit data (see Trace.h) */
      TriVerts         *d_tris    = 0;
      TriMeta          *d_triMeta = 0;
      WideBVH           wideBVH;
    };

#ifndef DPRT_OMP
    /*! computes prim refs and bounds for all triangles of one mesh */
    __global__
    void generateTriangleInputs(Kernel   kernel,
                                int      meshID,
                                PrimRef *primRefs,
                                impl_box_t *primBounds,
                                int      numTrisThisMesh,
                                TriangleMesh::DD mesh);
    
    /*! creates (allocates and fills) the leaf-ordered triangle
        arrays for a bvh that was built over the given prim refs: slot
        k of the arrays gets the triangle that bvh.primIDs[k] refers
        to. If d_refInstIDs is non-null, it specifies the instance ID
        of each prim ref (for 'flattened' models), else instIDs are
        -1 */
    void gatherTris(TriVerts *&d_tris,
                    TriMeta  *&d_triMeta,
                    const impl_bvh_t &bvh,
                    const PrimRef *d_primRefs,
                    const TriangleMesh::DD *d_meshes,
                    const int *d_refInstIDs);
#endif

    inline __cubql_both
    impl_triangle_t TriangleMesh::DD::getTriangle(uint32_t primID, bool dbg) const
    {
      vec3i idx = indices[primID];
      if (dbg) dout << "triangle #" << primID << " indices " << idx << "\n";
      impl_triangle_t tri;
      tri.a = vertices[idx.x];
      tri.b = vertices[idx.y];
      tri.c = vertices[idx.z];

      if (dbg) {
        dout << " v0 " << tri.a << "\n";
        dout << " v1 " << tri.b << "\n";
        dout << " v2 " << tri.c << "\n";
      }
      return tri;
    }

    inline __cubql_both
    impl_triangle_t TrianglesGroup::DD::getTriangle(PrimRef prim, bool dbg) const
    {
      const TriangleMesh::DD &mesh = meshes[prim.geomID];
      impl_triangle_t tri = mesh.getTriangle(prim.primID,dbg);
      return tri;
    }
    
  }
} // ::dprt
