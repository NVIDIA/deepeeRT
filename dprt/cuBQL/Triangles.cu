// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "dprt/cuBQL/Triangles.h"

namespace dprt {
  namespace cubql_cuda {

    /*! triangle mesh representation on the device */
    __dprt_global
    void generateTriangleInputs(Kernel   kernel,
                                int      meshID,
                                PrimRef *primRefs,
                                impl_box_t *primBounds,
                                int      numTrisThisMesh,
                                TriangleMesh::DD mesh)
    {
      int tid = kernel.workIdx();
      if (tid >= numTrisThisMesh) return;

      vec3i idx = mesh.indices[tid];
      impl_box_t bb;
      bb.extend(mesh.vertices[idx.x]);
      bb.extend(mesh.vertices[idx.y]);
      bb.extend(mesh.vertices[idx.z]);

      primRefs[tid] = { meshID, tid };
      primBounds[tid] = bb;
    }
    
#ifndef DPRT_OMP
    __global__
    void g_gatherTris(TriVerts *tris,
                      TriMeta  *meta,
                      const uint32_t *bvhPrimIDs,
                      uint32_t  numPrims,
                      const PrimRef *primRefs,
                      const TriangleMesh::DD *meshes,
                      const int *refInstIDs)
    {
      uint32_t tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numPrims) return;
      uint32_t refID = bvhPrimIDs[tid];
      PrimRef ref = primRefs[refID];
      const TriangleMesh::DD &mesh = meshes[ref.geomID];
      vec3i idx = mesh.indices[ref.primID];
      tris[tid] = { mesh.vertices[idx.x],
                    mesh.vertices[idx.y],
                    mesh.vertices[idx.z] };
      meta[tid] = { ref.primID,
                    refInstIDs ? refInstIDs[refID] : -1,
                    mesh.userData,
                    refID };
    }

    void gatherTris(TriVerts *&d_tris,
                    TriMeta  *&d_triMeta,
                    const impl_bvh_t &bvh,
                    const PrimRef *d_primRefs,
                    const TriangleMesh::DD *d_meshes,
                    const int *d_refInstIDs)
    {
      uint32_t n = bvh.numPrims;
      cudaMalloc((void**)&d_tris,    std::max(n,1u)*sizeof(TriVerts));
      cudaMalloc((void**)&d_triMeta, std::max(n,1u)*sizeof(TriMeta));
      if (n > 0)
        g_gatherTris<<<divRoundUp(n,128u),128>>>
          (d_tris,d_triMeta,bvh.primIDs,n,d_primRefs,d_meshes,d_refInstIDs);
      CUBQL_CUDA_SYNC_CHECK();
    }
#endif
    
    TriangleMesh::TriangleMesh(Context         *context,
                               uint64_t         userData,
                               const vec3d     *vertexArray,
                               int              vertexCount,
                               const vec3i     *indexArray,
                               int              indexCount)
      : dprt::TriangleMesh(context,userData,
                         vertexArray,vertexCount,
                         indexArray,indexCount),
        vertices(context,vertexArray,vertexCount),
        indices(context,indexArray,indexCount)
    {}
    
    TrianglesGroup::TrianglesGroup(Context *context,
                                   const std::vector<dprt::TriangleMesh *> &meshes)
      : dprt::TrianglesGroup(context,meshes)
    {
#ifndef DPRT_OMP
      CUBQL_CUDA_SYNC_CHECK();
      SetActiveGPU forDuration(context->gpuID);
#endif
      int numTrisTotal = 0;
      std::vector<TriangleMesh::DD> devMeshes;
      for (auto _geom : meshes) {
        TriangleMesh *geom = (TriangleMesh*)_geom;
        devMeshes.push_back(geom->getDD());
        h_meshPrimCounts.push_back((int)geom->indices.count);
        numTrisTotal += geom->indices.count;
      }
      h_meshDDs = devMeshes;
      impl_box_t   *d_primBounds = nullptr;
#ifdef DPRT_OMP
      d_meshDDs
        = (TriangleMesh::DD*)
        omp_target_alloc(devMeshes.size()*sizeof(TriangleMesh::DD),
                         context->gpuID);
      omp_target_memcpy(d_meshDDs,devMeshes.data(),
                        devMeshes.size()*sizeof(TriangleMesh::DD),
                        0,0,
                        context->gpuID,
                        context->hostID);
      d_primRefs
        = (PrimRef*)omp_target_alloc(numTrisTotal*sizeof(*d_primRefs),
                                     context->gpuID);
      d_primBounds
        = (impl_box_t*)omp_target_alloc(numTrisTotal*sizeof(*d_primBounds),
                                     context->gpuID);
#else
      cudaMalloc((void **)&d_meshDDs,
                 devMeshes.size()*sizeof(TriangleMesh::DD));
      cudaMemcpy((void*)d_meshDDs,devMeshes.data(),
                 devMeshes.size()*sizeof(TriangleMesh::DD),cudaMemcpyDefault);
      
      cudaMalloc((void **)&d_primRefs,numTrisTotal*sizeof(*d_primRefs));

      cudaMalloc((void **)&d_primBounds,numTrisTotal*sizeof(*d_primBounds));
#endif
      
      int offset = 0;
      for (int meshID=0;meshID<(int)meshes.size();meshID++) {
        TriangleMesh *mesh = (TriangleMesh *)meshes[meshID];
        int count = mesh->indices.count;
#if DPRT_OMP
        TriangleMesh::DD meshDD = mesh->getDD();
# pragma omp target device(context->gpuID)
# pragma omp teams distribute parallel for
        for (int i=0;i<count;i++)
          generateTriangleInputs(Kernel{i},
                                 meshID,
                                 d_primRefs+offset,
                                 d_primBounds+offset,
                                 count,
                                 meshDD);
#else
        int bs = 128;
        int nb = divRoundUp(count,bs);
        generateTriangleInputs<<<nb,bs>>>(Kernel{},
                                          meshID,
                                          d_primRefs+offset,
                                          d_primBounds+offset,
                                          count,
                                          mesh->getDD());
#endif
        offset += count;
      }
#if DPRT_OMP
      // temporarily copy all back to host because we need to use
      // cubql host builder...
      std::vector<PrimRef> h_primRefs(numTrisTotal);
      omp_target_memcpy(h_primRefs.data(),d_primRefs,
                        h_primRefs.size()*sizeof(h_primRefs[0]),
                        0,0,
                        context->hostID,
                        context->gpuID);
      std::vector<impl_box_t> h_primBounds(numTrisTotal);
      omp_target_memcpy(h_primBounds.data(),d_primBounds,
                        h_primBounds.size()*sizeof(h_primBounds[0]),
                        0,0,
                        context->hostID,
                        context->gpuID);

      impl_bvh_t h_bvh;
      cuBQL::cpu::spatialMedian(h_bvh,
                                h_primBounds.data(),
                                numTrisTotal,
                                ::cuBQL::BuildConfig());
      bvh = h_bvh;
      // --
      bvh.nodes = (typename impl_bvh_t::Node *)
        omp_target_alloc(bvh.numNodes*sizeof(*bvh.nodes),
                         context->gpuID);
      omp_target_memcpy(bvh.nodes,h_bvh.nodes,
                        bvh.numNodes*sizeof(*bvh.nodes),
                        0,0,
                        context->gpuID,
                        context->hostID);
      // --
      bvh.primIDs = (uint32_t *)
        omp_target_alloc(bvh.numPrims*sizeof(*bvh.primIDs),context->gpuID);
      omp_target_memcpy(bvh.primIDs,h_bvh.primIDs,
                        bvh.numPrims*sizeof(*bvh.primIDs),
                        0,0,
                        context->gpuID,
                        context->hostID);
      cuBQL::cpu::freeBVH(h_bvh);
      //--      
      omp_target_free(d_primBounds,context->gpuID);
#else
      cudaStreamSynchronize(0);
      
      // std::cout << "#dpr: building BVH over " << prettyNumber(numTrisTotal)
      //           << " triangles" << std::endl;
      CUBQL_CUDA_SYNC_CHECK();
      DeviceMemoryResource memResource;
#if 0
      ::cuBQL::gpuBuilder(bvh,
                          d_primBounds,
                          numTrisTotal,
                          ::cuBQL::BuildConfig(),
                          0,
                          memResource);
#else
      ::cuBQL::cuda::sahBuilder(bvh,
                                d_primBounds,
                                numTrisTotal,
                                ::cuBQL::BuildConfig(),
                                0,
                                memResource);
#endif
      // std::cout << "#dpr: ... bvh built." << std::endl;
      
      cudaFree(d_primBounds);
      CUBQL_CUDA_SYNC_CHECK();
      gatherTris(d_tris,d_triMeta,bvh,d_primRefs,d_meshDDs,nullptr);
      wideBVH = collapseToWide(bvh,false);
#endif
    }
  
    TrianglesGroup::~TrianglesGroup()
    {
#if DPRT_OMP
      omp_target_free(bvh.primIDs,context->gpuID);
      omp_target_free(bvh.nodes,context->gpuID);
      omp_target_free(d_meshDDs,context->gpuID);
      omp_target_free(d_primRefs,context->gpuID);
#else
      CUBQL_CUDA_SYNC_CHECK();
      cudaFree(d_meshDDs);
      cudaFree(d_primRefs);
      cudaFree(d_tris);
      cudaFree(d_triMeta);
      freeWide(wideBVH);
      ::cuBQL::cuda::free(bvh);
      CUBQL_CUDA_SYNC_CHECK();
#endif
    }

  }
}

    
