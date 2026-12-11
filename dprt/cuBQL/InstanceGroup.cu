#include <cstring>
#include <map>
#include <cub/cub.cuh>
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "dprt/cuBQL/InstanceGroup.h"
#include "dprt/cuBQL/Triangles.h"

namespace dprt {
  extern "C" {
    extern int dprt_dbg_rayID;
  }
  
  namespace cubql_cuda {

    __dprt_global
    void g_prepareInstances(Kernel kernel,
                            int numInstances,
                            InstanceGroup::InstancedObjectDD *instances,
                            bool hasTransforms,
                            impl_affine_t *worldToObjectXfms,
                            impl_affine_t *objectToWorldXfms,
                            impl_box_t *d_instBounds,
                            bool *hasAnyActualTransform)
    {
      int tid = kernel.workIdx();//threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numInstances) return;
      impl_affine_t xfm;
      if (!hasTransforms) {
        xfm = impl_affine_t();
        objectToWorldXfms[tid] = xfm;
      } else {
        xfm = objectToWorldXfms[tid];
      }

      worldToObjectXfms[tid] = rcp(xfm);
      instances[tid].hasXfm = (xfm != impl_affine_t());
      if (instances[tid].hasXfm) {
        *hasAnyActualTransform = true;
      }

      impl_box_t objBounds = instances[tid].group.bvh.nodes[0].bounds;
      impl_vec_t b0 = objBounds.lower;
      impl_vec_t b1 = objBounds.upper;
      impl_box_t instBounds;
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b0.x,b0.y,b0.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b0.x,b0.y,b1.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b0.x,b1.y,b0.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b0.x,b1.y,b1.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b1.x,b0.y,b0.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b1.x,b0.y,b1.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b1.x,b1.y,b0.z)));
      instBounds.extend(xfmPoint(xfm,impl_vec_t(b1.x,b1.y,b1.z)));
      d_instBounds[tid] = instBounds;
    }
    
    InstanceGroup::
    InstanceGroup(Context *context,
                  const std::vector<dprt::TrianglesGroup *> &groups,
                  const DPRTAffine *transforms)
      : dprt::InstanceGroup(context,groups,transforms),
        numInstances((int)groups.size())
    {
#if DPRT_OMP
#else
      CUBQL_CUDA_SYNC_CHECK();
#endif
      assert(numInstances > 0);
      std::vector<InstancedObjectDD> instanceDDs;
      for (auto _group : groups) {
        InstancedObjectDD instance;
        TrianglesGroup *group = (TrianglesGroup*)_group;
        instance.group = group->getDD();
        instanceDDs.push_back(instance);
      }

#if DPRT_OMP
      d_instanceDDs = (InstancedObjectDD*)
        omp_target_alloc(numInstances*sizeof(*d_instanceDDs),
                         context->gpuID);
      omp_target_memcpy(d_instanceDDs,
                        instanceDDs.data(),
                        numInstances*sizeof(*d_instanceDDs),
                        0,0,
                        context->gpuID,
                        context->hostID);
      
      d_worldToObjectXfms  = (impl_affine_t*)
        omp_target_alloc(numInstances*sizeof(impl_affine_t),context->gpuID);
      d_objectToWorldXfms  = (impl_affine_t*)
        omp_target_alloc(numInstances*sizeof(impl_affine_t),context->gpuID);
      d_hasAnyActualTransform = (bool *)
        omp_target_alloc(1*sizeof(bool),context->gpuID);
      hasAnyActualTransform = false;
      omp_target_memcpy(d_hasAnyActualTransform,
                        &hasAnyActualTransform,
                        1*sizeof(bool),
                        0,0,
                        context->gpuID,
                        context->hostID);

      if (transforms) {
        if (std::is_same<impl_affine_t,affine3d>()) {
          // internal format is doubles (input format is _always_
          // doubles!); just copy
          omp_target_memcpy(d_objectToWorldXfms,
                            transforms,
                            numInstances*sizeof(impl_affine_t),
                            0,0,
                            context->gpuID,
                            context->hostID);
        } else {
          // internal format is floats, but input format is (_always_!)
          // doubles; convert to internal format first.
          std::vector<impl_scalar_t> tmp(numInstances*12);
          for (int i=0;i<tmp.size();i++)
            tmp[i] = impl_scalar_t(((double *)transforms)[i]);
          omp_target_memcpy(d_objectToWorldXfms,
                            (impl_affine_t*)tmp.data(),
                            numInstances*sizeof(impl_affine_t),
                            0,0,
                            context->gpuID,
                            context->hostID);
        }
      }
      impl_box_t *d_instBounds = 0;
      cudaMalloc((void**)&d_instBounds,
                 numInstances*sizeof(impl_box_t));
# pragma omp target device(context->gpuID)
# pragma omp teams distribute parallel for
      for (int i=0;i<numInstances;i++)
        g_prepareInstances
        // <<<divRoundUp(numInstances,128),128>>>
          (Kernel{i},
           numInstances,
           d_instanceDDs,
           transforms != 0,
           d_worldToObjectXfms,
           d_objectToWorldXfms,
           d_instBounds,
           d_hasAnyActualTransform
           );

      omp_target_memcpy(&hasAnyActualTransform,
                        d_hasAnyActualTransform,
                        1*sizeof(bool),
                        0,0,
                        context->hostID,
                        context->gpuID);
#else
      cudaMalloc((void**)&d_instanceDDs,
                 numInstances*sizeof(*d_instanceDDs));
      cudaMemcpy(d_instanceDDs,
                 instanceDDs.data(),
                 numInstances*sizeof(*d_instanceDDs),
                 cudaMemcpyDefault);
      
      cudaMalloc((void**)&d_worldToObjectXfms,
                 numInstances*sizeof(impl_affine_t));
      cudaMalloc((void**)&d_objectToWorldXfms,
                 numInstances*sizeof(impl_affine_t));
      cudaMalloc((void**)&d_hasAnyActualTransform,
                 1*sizeof(bool));
      if (transforms) {
        if (std::is_same<impl_affine_t,affine3d>()) {
          cudaMemcpy(d_objectToWorldXfms,
                     transforms,
                     numInstances*sizeof(impl_affine_t),
                     cudaMemcpyDefault);
        } else {
          std::vector<impl_scalar_t> tmp(numInstances*12);
          for (int i=0;i<tmp.size();i++)
            tmp[i] = impl_scalar_t(((double *)transforms)[i]);
          cudaMemcpy(d_objectToWorldXfms,
                     (impl_affine_t*)tmp.data(),
                     numInstances*sizeof(impl_affine_t),
                     cudaMemcpyDefault);
        }
      }
      impl_box_t *d_instBounds = 0;
      cudaMalloc((void**)&d_instBounds,
                 numInstances*sizeof(impl_box_t));
      hasAnyActualTransform = false;
      cudaMemcpy(d_hasAnyActualTransform,
                 &hasAnyActualTransform,
                 1*sizeof(bool),
                 cudaMemcpyDefault);
      g_prepareInstances
        <<<divRoundUp(numInstances,128),128>>>
        (Kernel{},
         numInstances,
         d_instanceDDs,
         transforms != 0,
         d_worldToObjectXfms,
         d_objectToWorldXfms,
         d_instBounds,
         d_hasAnyActualTransform
         );
      CUBQL_CUDA_SYNC_CHECK();
      cudaMemcpy(&hasAnyActualTransform,
                 d_hasAnyActualTransform,
                 1*sizeof(bool),
                 cudaMemcpyDefault);
#endif

      ::cuBQL::BuildConfig buildConfig;
      buildConfig.maxAllowedLeafSize = 1;
#if DPRT_OMP
      std::vector<impl_box_t> h_instBounds(numInstances);
      omp_target_memcpy(h_instBounds.data(),
                        d_instBounds,
                        numInstances*sizeof(*d_instBounds),
                        0,0,context->hostID,context->gpuID);
      impl_bvh_t h_bvh;
      cuBQL::cpu::spatialMedian(h_bvh,
                                h_instBounds.data(),
                                numInstances,
                                buildConfig);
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
      omp_target_free(d_instBounds,context->gpuID);
#else
      DeviceMemoryResource memResource;
      ::cuBQL::cuda::sahBuilder(bvh,
                                d_instBounds,
                                numInstances,
                                buildConfig,
                                0,
                                memResource);
      
      CUBQL_CUDA_SYNC_CHECK();
      cudaFree(d_instBounds);

      firstGroupTriBVH = instanceDDs[0].group.triBVH;
      tlasWide = collapseToWide(bvh,true);
      cudaMalloc((void**)&d_rayCounter,sizeof(int));
      if (numInstances > 1 && !hasAnyActualTransform)
        buildFlattened(groups);
#endif
    }

#ifndef DPRT_OMP
    __global__ void g_fillInt(int *array, int count, int value)
    {
      int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid < count) array[tid] = value;
    }
    
    void InstanceGroup::buildFlattened(const std::vector<dprt::TrianglesGroup *> &groups)
    {
      SetActiveGPU forDuration(context->gpuID);
      // one 'flat mesh' per (instance,mesh) pair
      std::vector<TriangleMesh::DD> flatMeshes;
      std::vector<int> flatMeshCounts, flatMeshInst;
      size_t numPrims = 0;
      for (int instID=0;instID<numInstances;instID++) {
        TrianglesGroup *group = (TrianglesGroup*)groups[instID];
        for (size_t m=0;m<group->h_meshDDs.size();m++) {
          flatMeshes.push_back(group->h_meshDDs[m]);
          flatMeshCounts.push_back(group->h_meshPrimCounts[m]);
          flatMeshInst.push_back(instID);
          numPrims += group->h_meshPrimCounts[m];
        }
      }
      if (numPrims >= (1ull<<31)) return; // too large; keep instancing
      
      TriangleMesh::DD *d_flatMeshes = 0;
      PrimRef    *d_primRefs = 0;
      impl_box_t *d_primBounds = 0;
      int        *d_refInstIDs = 0;
      cudaMalloc((void**)&d_flatMeshes,flatMeshes.size()*sizeof(flatMeshes[0]));
      cudaMemcpy(d_flatMeshes,flatMeshes.data(),
                 flatMeshes.size()*sizeof(flatMeshes[0]),cudaMemcpyDefault);
      cudaMalloc((void**)&d_primRefs,  numPrims*sizeof(PrimRef));
      cudaMalloc((void**)&d_primBounds,numPrims*sizeof(impl_box_t));
      cudaMalloc((void**)&d_refInstIDs,numPrims*sizeof(int));
      size_t offset = 0;
      for (size_t m=0;m<flatMeshes.size();m++) {
        int count = flatMeshCounts[m];
        if (count > 0) {
          int bs = 128, nb = divRoundUp(count,bs);
          generateTriangleInputs<<<nb,bs>>>(Kernel{},(int)m,
                                            d_primRefs+offset,
                                            d_primBounds+offset,
                                            count,flatMeshes[m]);
          g_fillInt<<<nb,bs>>>(d_refInstIDs+offset,count,flatMeshInst[m]);
        }
        offset += count;
      }
      CUBQL_CUDA_SYNC_CHECK();
      DeviceMemoryResource memResource;
      ::cuBQL::cuda::sahBuilder(flatBVH,
                                d_primBounds,
                                (uint32_t)numPrims,
                                ::cuBQL::BuildConfig(),
                                0,
                                memResource);
      CUBQL_CUDA_SYNC_CHECK();
      cudaFree(d_primBounds);
      gatherTris(d_flatTris,d_flatTriMeta,flatBVH,
                 d_primRefs,d_flatMeshes,d_refInstIDs);
      cudaFree(d_primRefs);
      cudaFree(d_refInstIDs);
      cudaFree(d_flatMeshes);
      flatWide = collapseToWide(flatBVH,false);
      // the flat BVH's leaves index the leaf-ordered triangle arrays,
      // we no longer need its primIDs
      isFlattened = true;
      CUBQL_CUDA_SYNC_CHECK();
    }
#endif

    InstanceGroup::~InstanceGroup()
    {
#if DPRT_OMP
      omp_target_free(d_instanceDDs,context->gpuID);
      omp_target_free(d_objectToWorldXfms,context->gpuID);
      omp_target_free(d_worldToObjectXfms,context->gpuID);
#else
      cudaFree(d_instanceDDs);
      cudaFree(d_objectToWorldXfms);
      cudaFree(d_worldToObjectXfms);
      cudaFree(d_hasAnyActualTransform);
      cudaFree(d_rayCounter);
      freeWide(tlasWide);
      ::cuBQL::cuda::free(bvh);
      if (isFlattened) {
        cudaFree(d_flatTris);
        cudaFree(d_flatTriMeta);
        freeWide(flatWide);
        ::cuBQL::cuda::free(flatBVH);
      }
#endif
    }
    
    InstanceGroup::DD InstanceGroup::getDD() const
    {
      return { d_instanceDDs,
               d_worldToObjectXfms,
               bvh };
    }

    __dprt_global
    void g_traceRays_twoLevel(Kernel kernel,
                              /*! the device data for the instancegroup itself */
                              InstanceGroup::DD world,
                              DPRTRay *rays,
                              DPRTHit *hits,
                              size_t numRays,
                              uint64_t flags,
                              int dbgRayID)
    {
      int tid = kernel.workIdx();
      if (tid >= numRays) return;

      if (rays[tid].tMax <= 0.) return;
      
#ifdef NDEBUG
      const bool dbg = false;
#else
      // bool dbg = (tid == 512*1024+512);
      bool dbg = (tid == dbgRayID);
#endif

      DPRTHit hit = hits[tid];
      hit.primID = -1;
      hit.instID = -1;
      hit.t = 1e30;
      struct ObjectSpaceTravState {
        int instID = -1;
        InstanceGroup::InstancedObjectDD instance;
        impl_ray_t ray;
      } objectSpace;
      impl_ray_t worldRay(impl_vec_t((const vec3d&)rays[tid].origin),
                          impl_vec_t((const vec3d&)rays[tid].direction),
                          impl_scalar_t(rays[tid].tMin),
                          impl_scalar_t(rays[tid].tMax));
      auto intersectPrim
        = [&hit,&worldRay,&objectSpace,flags,dbg](uint32_t primID)
        -> double
      {
        if (dbg)
          printf("intersectPrim %i\n",primID);
        impl_RayTriangleIntersection isec;
        auto &group = objectSpace.instance.group;
        PrimRef prim = group.primRefs[primID];
        const impl_triangle_t tri = group.getTriangle(prim,dbg);

        auto getNormal = [tri]() { return cross(tri.b-tri.a,tri.c-tri.a); };
        bool culled = false;
        if (flags & DPRT_CULL_FRONT)
          culled |= (dot(getNormal(),objectSpace.ray.direction) <= 0.);
        if (flags & DPRT_CULL_BACK)
          culled |= (dot(getNormal(),objectSpace.ray.direction) >= 0.);
        if (dbg)
          dout << "culled? " << (int)culled << "\n";
        
        if (!culled && isec.compute(objectSpace.ray,tri,dbg)) {
          hit.primID = prim.primID;
          hit.instID = objectSpace.instID;
          hit.geomUserData = group.meshes[prim.geomID].userData;
          hit.t = isec.t;
          worldRay.tMax = isec.t;
          objectSpace.ray.tMax = isec.t;
          if (dbg)
            dout << "*** HIT *** at " << hit.t << "\n";
        }
        return worldRay.tMax;
      };
      auto enterBlas = [world,worldRay,&objectSpace,dbg]
        (impl_ray_t &out_ray,
         impl_bvh_t &out_bvh,
         int instID) 
      {
        objectSpace.instance = world.instancedGroups[instID];
        objectSpace.instID = instID;
        objectSpace.ray = worldRay;
        if (objectSpace.instance.hasXfm) {
          impl_affine_t worldToObjectXfm
            = world.worldToObjectXfms[instID];
          objectSpace.ray.origin
            = xfmPoint(worldToObjectXfm,worldRay.origin);
          objectSpace.ray.direction
            = xfmVector(worldToObjectXfm,worldRay.direction);
        }
        out_ray = objectSpace.ray;
        if (dbg) dout << "out ray " << out_ray << "\n";
        out_bvh = objectSpace.instance.group.bvh;
        // out_bvh.nodes = objectSpace.instance.group.bvh.nodes;
      };
      auto leaveBlas = []() -> void {
        /* nothing to do */
      };
      
      ::cuBQL::shrinkingRayQuery::twoLevel::forEachPrim
          (enterBlas,leaveBlas,intersectPrim,world.bvh,worldRay,dbg);

      if (dbg)
        dout << "REPORTED HIT DIST at " << hit.t
             << " idx " << hit.primID << "\n";
      
      hits[tid] = hit;
    }

    
    __dprt_global
    void g_traceRays_noInstances(Kernel kernel,
                                 /*! the device data for the instancegroup itself */
                                 InstanceGroup::DD world,
                                 DPRTRay *rays,
                                 DPRTHit *hits,
                                 int numRays,
                                 uint64_t flags,
                                 int dprt_dbg_rayID)
    {
      int tid = kernel.workIdx();//threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numRays) return;

#ifdef NDEBUG
      const bool dbg = false;
#else
      bool dbg = tid == dprt_dbg_rayID;
#endif

      DPRTHit hit = hits[tid];
      hit.primID = -1;
      hit.instID = -1;
      hit.t = 1e30;
      
      auto object_instance = world.instancedGroups[0];

      impl_ray_t worldRay(impl_vec_t((const vec3d&)rays[tid].origin),
                          impl_vec_t((const vec3d&)rays[tid].direction),
                          impl_scalar_t(rays[tid].tMin),
                          impl_scalar_t(rays[tid].tMax));
      // impl_ray_t worldRay((const vec3d&)rays[tid].origin,
      //                     (const vec3d&)rays[tid].direction,
      //                     rays[tid].tMin,
      //                     rays[tid].tMax);
      
      auto intersectPrim
        = [&hit,&worldRay,object_instance,flags,dbg](uint32_t primID)
        -> double
      {
        impl_RayTriangleIntersection isec;
        auto &group = object_instance.group;
        PrimRef prim = group.primRefs[primID];
        const impl_triangle_t tri = group.getTriangle(prim);

        auto getNormal = [tri]() { return cross(tri.b-tri.a,tri.c-tri.a); };
        bool culled = false;
        if (flags & DPRT_CULL_FRONT)
          culled |= (dot(getNormal(),worldRay.direction) <= 0.);
        if (flags & DPRT_CULL_BACK)
          culled |= (dot(getNormal(),worldRay.direction) >= 0.);
        if (!culled && isec.compute(worldRay,tri,dbg)) {
          hit.primID = prim.primID;
          hit.geomUserData = group.meshes[prim.geomID].userData;
          hit.instID = 0;//object_instance.instID;
          // hit.geomUserData = group.meshes[prim.geomID].userData;
          hit.t = isec.t;
          worldRay.tMax = isec.t;
        }
        return worldRay.tMax;
      };
      
      ::cuBQL::shrinkingRayQuery::forEachPrim
          (intersectPrim,object_instance.group.bvh,worldRay,dbg);
      
      hits[tid] = hit;
    }

    


#ifndef DPRT_OMP
    // ==================================================================
    // fast trace kernels
    // ==================================================================

    /*! direction as used for box tests: zero components replaced by
        a tiny value (same as cuBQL's ray queries) */
    inline __device__ impl_vec_t boxTestDir(impl_vec_t d)
    {
      if (d.x == impl_scalar_t(0)) d.x = impl_scalar_t(1e-20);
      if (d.y == impl_scalar_t(0)) d.y = impl_scalar_t(1e-20);
      if (d.z == impl_scalar_t(0)) d.z = impl_scalar_t(1e-20);
      return d;
    }

    /*! cheap min/max for doubles: sm_100 has no native fp64 min/max,
        and fmin/fmax compile to ~6 instructions each (incl NaN
        handling, which we do not need here) */
    /*! NOTE: like fmin/fmax these ignore a NaN in 'b' (but not in
        'a'), so 'a' should be the accumulated value */
    inline __device__ double fastMin(double a, double b) { return (b < a) ? b : a; }
    inline __device__ double fastMax(double a, double b) { return (b > a) ? b : a; }
    inline __device__ float  fastMin(float a, float b)   { return fminf(a,b); }
    inline __device__ float  fastMax(float a, float b)   { return fmaxf(a,b); }

    /*! ray-triangle test incl. culling flags; same arithmetic as the
        reference (cuBQL RayTriangleIntersection_t::compute()) */
  // a*b - c*d
#define DPRT_TRI_CROSS(a,b,c,d) __fma_rn((a),(b),-__dmul_rn((c),(d)))
#define DPRT_TRI_DOT(a,b) __fma_rn((a).z,(b).z,__fma_rn((a).y,(b).y,__dmul_rn((a).x,(b).x)))
    /*! INCL: also accept t == ray.tMax (for exact-distance tie breaks) */
    template<bool FAST, bool INCL = false>
    inline __device__ bool intersectTri(const TriVerts &tv,
                                        const impl_ray_t &ray,
                                        uint64_t flags,
                                        impl_scalar_t &t,
                                        impl_scalar_t &u,
                                        impl_scalar_t &v)
    {
      impl_triangle_t tri;
      tri.a = tv.a; tri.b = tv.b; tri.c = tv.c;
      if (flags & (DPRT_CULL_FRONT|DPRT_CULL_BACK)) {
        impl_vec_t N = cross(tri.b-tri.a,tri.c-tri.a);
        impl_scalar_t cosND = dot(N,ray.direction);
        if ((flags & DPRT_CULL_FRONT) && cosND <= 0.) return false;
        if ((flags & DPRT_CULL_BACK)  && cosND >= 0.) return false;
      }
    if (FAST) {
      // same arithmetic as cuBQL's RayTriangleIntersection_t::compute()
      // (so t, u and v are bitwise the same), but the u < 0 / v < 0
      // rejections are decided from the signs of numerator and
      // denominator before doing the two divisions
      // (t is computed with explicit roundings, so the compiler's fma
      // contraction choices - which depend on the surrounding code - can
      // not change it: cross(a,b).x = fma(a.y,b.z,-(b.y*a.z)) etc., and
      // dot(a,b) = fma(a.z,b.z,fma(a.y,b.y,a.x*b.x)), as cuBQL's cross()
      // and dot() get contracted)
      const impl_vec_t v0 = tri.a, e1 = tri.b-tri.a, e2 = tri.c-tri.a;
      auto xcross = [](const impl_vec_t &a, const impl_vec_t &b) {
        return impl_vec_t(DPRT_TRI_CROSS(a.y,b.z,b.y,a.z),
                          DPRT_TRI_CROSS(a.z,b.x,b.z,a.x),
                          DPRT_TRI_CROSS(a.x,b.y,b.x,a.y));
      };
      auto xdot = [](const impl_vec_t &a, const impl_vec_t &b) -> impl_scalar_t {
        return DPRT_TRI_DOT(a,b);
      };
      const impl_vec_t N = xcross(e1,e2);
      if (N == impl_vec_t(0.)) return false;
      const impl_scalar_t dN = xdot(ray.direction,N);
      if (fabs(dN) < 1e-12) return false;
      const impl_vec_t w = ray.origin-v0;
      const impl_scalar_t tt = -xdot(w,N)/dN;
      if (tt <= ray.tMin || (INCL ? tt > ray.tMax : tt >= ray.tMax)) return false;
      const impl_vec_t P = (ray.origin - v0) + tt*ray.direction;
      impl_scalar_t e1u,e2u,Pu,e1v,e2v,Pv;
      if (fabs(N.x) >= max(fabs(N.y),fabs(N.z))) {
        e1u = e1.y; e2u = e2.y; Pu = P.y;
        e1v = e1.z; e2v = e2.z; Pv = P.z;
      } else if (fabs(N.y) > fabs(N.z)) {
        e1u = e1.x; e2u = e2.x; Pu = P.x;
        e1v = e1.z; e2v = e2.z; Pv = P.z;
      } else {
        e1u = e1.x; e2u = e2.x; Pu = P.x;
        e1v = e1.y; e2v = e2.y; Pv = P.y;
      }
      auto det = [](impl_scalar_t a, impl_scalar_t b,
                    impl_scalar_t c, impl_scalar_t d) -> impl_scalar_t
      { return a*d - c*b; };
      if (det(e1u,e1v,e2u,e2v) == 0.) return false;
      const impl_scalar_t den = det(e1u,e2u,e1v,e2v);
      const impl_scalar_t nu  = det(Pu,e2u,Pv,e2v);
      const impl_scalar_t nv  = det(e1u,Pu,e1v,Pv);
      // u = nu/den < 0 <=> nu and den have opposite signs (nu != 0)
      if ((nu < 0.) != (den < 0.) && nu != 0.) return false;
      if ((nv < 0.) != (den < 0.) && nv != 0.) return false;
      const impl_scalar_t uu = nu/den;
      const impl_scalar_t vv = nv/den;
      if ((uu < 0.) || (vv < 0.) || ((uu+vv) > 1.)) return false;
      t = tt; u = uu; v = vv;
      return true;
    } else {
      impl_RayTriangleIntersection isec;
      if (INCL) {
        impl_ray_t r = ray;
        r.tMax = nextafter(ray.tMax,impl_scalar_t(INFINITY));
        if (!isec.compute(r,tri)) return false;
      } else
        if (!isec.compute(ray,tri)) return false;
      t = isec.t; u = isec.u; v = isec.v;
      return true;
    }
    }

    inline __device__ void writeHit(DPRTHit *hits, int tid,
                                    const TriMeta *meta,
                                    int hitIdx, int instID,
                                    double t, double u, double v)
    {
      DPRTHit hit;
      if (hitIdx < 0) {
        hit.primID = -1;
        hit.instID = -1;
        hit.geomUserData = 0;
        hit.t = 1e30;
        hit.u = hit.v = 0.;
      } else {
        TriMeta m = meta[hitIdx];
        hit.primID = m.primID;
        hit.instID = instID < 0 ? m.instID : instID;
        hit.geomUserData = m.userData;
        hit.t = t;
        hit.u = u;
        hit.v = v;
      }
      hits[tid] = hit;
    }

    // ==================================================================
    // 4-wide, persistent, speculative traversal
    // ==================================================================

    /*! everything the wide trace kernel needs */
    struct WideTraceParams {
      /*! single-level: the bvh to trace; two-level: unused */
      TriBVH   bvh;
      /*! single-level: instID to report (-1: from each tri's meta) */
      int      instID;
      /*! two-level: instance-level bvh and instances */
      const WideNode *tlasNodes;
      const InstanceGroup::InstancedObjectDD *instances;
      const impl_affine_t *worldToObjectXfms;
      
      DPRTRay *rays;
      DPRTHit *hits;
      int      numRays;
      uint64_t flags;
      bool     skipInactiveRays;
      /*! once all rays are handed out, let idle lanes help the remaining
          rays of their warp (see g_traceWide) */
      bool     steal;
      /*! leave the search loop for the leaf loop once at least this many
          lanes have a postponed leaf (32: only when no lane is searching) */
      int      leafBreak;
    };

  /* relative margin on the culling distance: box entry distances and
     triangle distances are each rounded (a few ulps), so a box can come
     out a few ulps beyond a hit inside it; without a margin, which of two
     hits a few ulps apart is reported depends on traversal order. The
     margin only lets slightly more boxes through; every hit still has to
     beat the exact (unpadded) tMax in the FP64 triangle test. */
#define DPRT_CULL_EPS 0x1p-44
    /*! culling bound for a box entry distance against tMax */
    inline __device__ double cullBound(double tMax)
    { return tMax * (1.0 + DPRT_CULL_EPS); /* (a negative bound only gets
         tighter, which is fine: entry distances are >= tMin >= 0) */ }

    /*! box-test state of a ray: origin, reciprocal direction, and - for
        each axis - which plane row of a WideNode is near/far for this
        ray (so each step loads exactly the planes it needs) */
    /*! per-ray slab test data. COMPACT (used by the register-limited
        two-level kernel): no copy of the origin (the ray's is used), the
        far-plane scale is recomputed per node, and the near/far rows come
        from a sign mask; otherwise all of them are kept in registers */
    template<bool COMPACT>
    struct WideSlabRay {
      inline __device__ void set(const impl_vec_t &o, const impl_vec_t &d)
      {
        rcpDir = rcp(boxTestDir(d));
        // far-plane distances get the culling margin folded in (a
        // relative error on t is a relative error on rcp)
        if (!COMPACT) {
          org = o;
          rcpFar = rcpDir * impl_scalar_t(1.0 + DPRT_CULL_EPS);
          nr[0] = (rcpDir.x < 0) ? 3 : 0; fr[0] = 3-nr[0];
          nr[1] = (rcpDir.y < 0) ? 4 : 1; fr[1] = 5-nr[1];
          nr[2] = (rcpDir.z < 0) ? 5 : 2; fr[2] = 7-nr[2];
        } else
          neg = (rcpDir.x < 0 ? 1 : 0) | (rcpDir.y < 0 ? 2 : 0) | (rcpDir.z < 0 ? 4 : 0);
      }
      inline __device__ int nearRow(int a) const
      { return COMPACT ? a + 3*((neg>>a)&1) : nr[a]; }
      inline __device__ int farRow(int a)  const
      { return COMPACT ? a + 3 - 3*((neg>>a)&1) : fr[a]; }
      inline __device__ impl_vec_t farScale() const
      { return COMPACT ? rcpDir * impl_scalar_t(1.0 + DPRT_CULL_EPS) : rcpFar; }
      inline __device__ const impl_vec_t &origin(const impl_vec_t &rayOrg) const
      { return COMPACT ? rayOrg : org; }
      impl_vec_t rcpDir;
      impl_vec_t org, rcpFar;   // !COMPACT only
      int nr[3], fr[3];         // !COMPACT only
      int neg;                  // COMPACT only
    };

    /*! stack entry; inner node: count == 0 */
    struct WideRef { uint32_t offset, count; };

    /*! compare-and-swap on (sort key, cull distance, child ref) */
    inline __device__ void cswap(double &ka, double &da, WideRef &ra,
                                 double &kb, double &db, WideRef &rb)
    {
      const bool sw = kb < ka;
      const double tk = ka, td = da; const WideRef tr = ra;
      ka = sw ? kb : ka;  da = sw ? db : da;  ra = sw ? rb : ra;
      kb = sw ? tk : kb;  db = sw ? td : db;  rb = sw ? tr : rb;
    }
    
    /*! exact-distance tie-break key of a triangle */
    inline __device__ unsigned long long tieKey(int inst, uint32_t refID)
    { return ((unsigned long long)(uint32_t)inst << 32) | refID; }

    /*! a triangle found at exactly the ray's current tMax: does it
        replace the current hit? (rare: kept out of line) */
    __noinline__ __device__ bool tieWins(const TriMeta *meta, int idx, int inst,
                                         bool ownHitAtTMax,
                                         const TriMeta *hitMeta, int hitIdx, int hitInst,
                                         double tMax, const DPRTRay *rays, int rayID)
    {
      if (ownHitAtTMax)
        return tieKey(inst,meta[idx].refID) < tieKey(hitInst,hitMeta[hitIdx].refID);
      return tMax < rays[rayID].tMax;
    }

    /*! __match_any_sync() for a full warp; emulated before sm_70 */
    inline __device__ unsigned matchAnyFull(int v)
    {
#if __CUDA_ARCH__ >= 700
      return __match_any_sync(0xffffffffu,v);
#else
      unsigned m = 0;
      for (int i=0;i<32;i++)
        m |= (__shfl_sync(0xffffffffu,v,i) == v) ? (1u<<i) : 0u;
      return m;
#endif
    }

    /*! maps a double to a uint64 with the same ordering */
    inline __device__ unsigned long long orderedBits(double d)
    {
      const unsigned long long b = (unsigned long long)__double_as_longlong(d);
      return (b>>63) ? ~b : (b | 0x8000000000000000ull);
    }
    inline __device__ double fromOrderedBits(unsigned long long b)
    {
      return __longlong_as_double((long long)((b>>63) ? (b & 0x7fffffffffffffffull) : ~b));
    }
    /*! lane index of the n-th (0-based) set bit of mask */
    inline __device__ int nthSetBit(unsigned mask, int n)
    {
      for (int i=0;i<n;i++) mask &= mask-1;
      return __ffs(mask)-1;
    }
    template<typename T>
    inline __device__ T *shflPtr(T *ptr, int src)
    {
      return (T*)__shfl_sync(0xffffffffu,(unsigned long long)ptr,src);
    }
    inline __device__ impl_vec_t shflVec(const impl_vec_t &v, int src)
    {
      return impl_vec_t(__shfl_sync(0xffffffffu,v.x,src),
                        __shfl_sync(0xffffffffu,v.y,src),
                        __shfl_sync(0xffffffffu,v.z,src));
    }

    
    template<bool TWO_LEVEL, int BS, int MINB, int FETCH_BELOW>
    __global__ __launch_bounds__(BS,MINB)
    void g_traceWide(const WideTraceParams p, int *rayCounter)
    {
      enum { STACK_DEPTH = 128 };
      const unsigned FULL = 0xffffffffu;
      const int      lane = threadIdx.x & 31;
      const unsigned lanesBelow = (1u<<lane)-1u;

      // pass 2: only lane 0 fetches rays, the others start out as helpers
      bool active = false, exited = false;
      const int numRays = p.numRays;
      int polledCounter = 0, tailPoll = 0;
      int  rayID = -1;
      // ray for triangle tests (object space when in a blas)
      impl_ray_t  ray;
      WideSlabRay<TWO_LEVEL> slab;
      // two-level state
      impl_vec_t  worldOrg, worldDir;
      bool        inBlas = !TWO_LEVEL;
      int         blasStackBase = 0;
      int         curInst = -1;
      const WideNode *nodes_  = TWO_LEVEL ? p.tlasNodes : p.bvh.wideNodes;
      const TriVerts *tris_   = p.bvh.tris;
      const TriMeta  *meta_   = p.bvh.meta;
      // hit
      int hitIdx = -1, hitInst = -1;
      const TriMeta *hitMeta = nullptr;
      impl_scalar_t hit_u = 0., hit_v = 0.;
      // traversal
      WideRef       refStack[STACK_DEPTH];
      impl_scalar_t distStack[STACK_DEPTH];
      int stackPtr = 0;
      // entries below stackBottom were given away to helper lanes
      int stackBottom = 0;
      WideRef       node = { 0, 0 };
      impl_scalar_t nodeDist = 0.;
      bool          nodeValid = false;
      int leafBegin = 0, leafEnd = 0;
      // tail work stealing: once all rays are handed out, idle lanes
      // take sub-trees off the stacks of lanes still busy with a ray;
      // all lanes working on the same ray (an 'owner' lane and its
      // helpers) share their closest hit distance after every step,
      // and the owner writes the closest hit once all of them are done
      int  owner = lane;
      bool tailMode = false;
      impl_scalar_t hitT = 0.;
      __shared__ unsigned long long s_groupT[BS];
#define groupT (s_groupT + (threadIdx.x & ~31))

      auto leaveBlas = [&]() {
        ray.origin = worldOrg;
        ray.direction = worldDir;
        slab.set(worldOrg,worldDir);
        nodes_ = p.tlasNodes;
        inBlas = false;
      };
      auto pop = [&]() {
        while (true) {
          if (TWO_LEVEL && inBlas && stackPtr == blasStackBase) {
            // a postponed leaf needs this blas' object-space ray; stay
            // here until it is processed
            if (leafBegin < leafEnd) { nodeValid = false; return; }
            leaveBlas();
          }
          if (stackPtr == stackBottom) { nodeValid = false; return; }
          --stackPtr;
          if (distStack[stackPtr] > cullBound(ray.tMax)) continue;
          node = refStack[stackPtr];
          nodeDist = distStack[stackPtr];
          nodeValid = true;
          return;
        }
      };
      auto postponeLeaf = [&]() {
        if (nodeValid && inBlas && node.count != 0 && leafBegin == leafEnd) {
          leafBegin = (int)node.offset;
          leafEnd   = leafBegin + (int)node.count;
          pop();
        }
      };
      
      while (true) {
        // ------------------------------------------------------------------
        // fetch new rays for idle lanes
        // ------------------------------------------------------------------
        const bool wantsRay = !active && !exited;
        const unsigned fetchMask = __ballot_sync(FULL,wantsRay);
        if (fetchMask) {
          const int leader = __ffs(fetchMask)-1;
          int base = 0;
          if (lane == leader) base = atomicAdd(rayCounter,__popc(fetchMask));
          base = __shfl_sync(FULL,base,leader);
          if (wantsRay) {
            rayID = base + __popc(fetchMask & lanesBelow);
            if (rayID >= numRays) {
              exited = true;
            } else {
              const DPRTRay in = p.rays[rayID];
              if (!(p.skipInactiveRays && in.tMax <= 0.)) {
                const impl_vec_t org((const vec3d&)in.origin);
                const impl_vec_t dir((const vec3d&)in.direction);
                if (TWO_LEVEL) { worldOrg = org; worldDir = dir; }
                ray = impl_ray_t(org,dir,
                                 impl_scalar_t(in.tMin),
                                 impl_scalar_t(in.tMax));
                slab.set(org,dir);
                if (TWO_LEVEL) { nodes_ = p.tlasNodes; inBlas = false; }
                hitIdx = -1;
                stackPtr = stackBottom = 0;
                node = { 0, 0 };
                nodeDist = ray.tMin;
                nodeValid = true;
                leafBegin = leafEnd = 0;
                active = true;
              }
            }
          }
        }
        if (__all_sync(FULL,exited && !active)) return;
        tailMode = p.steal && __any_sync(FULL,exited);

        // ------------------------------------------------------------------
        // traverse
        // ------------------------------------------------------------------
        while (true) {
          if (tailMode) {
            // (1) all lanes on the same ray share the closest hit so far
            if (__any_sync(FULL,active && owner != lane)) {
              if (active && owner == lane) groupT[lane] = orderedBits(ray.tMax);
              __syncwarp();
              if (active && owner != lane)
                atomicMin(&groupT[owner],orderedBits(ray.tMax));
              __syncwarp();
              if (active) ray.tMax = fromOrderedBits(groupT[owner]);
              __syncwarp();
            }
            // (2) idle lanes take the bottom-most (= largest) pending
            // sub-trees off busy lanes' stacks; each busy lane can give
            // away several entries per round, one per idle lane
            const unsigned idle = __ballot_sync(FULL,!active);
            const int avail = active ? stackPtr - stackBottom : 0;
            const unsigned donors = __ballot_sync(FULL,avail > 0);
            if (idle && donors) {
              const int nIdle   = __popc(idle);
              const int nDonors = __popc(donors);
              const int tRank   = __popc(idle & lanesBelow);
              // idle lane tRank is assigned to donor (tRank % nDonors)
              // and takes that donor's (tRank / nDonors)'th entry
              const int src     = !active ? nthSetBit(donors,tRank % nDonors) : lane;
              const int myK     = tRank / nDonors;
              const int dRank   = __popc(donors & lanesBelow);
              // number of entries this lane gives away
              const int nGive   = (avail > 0)
                ? min(avail,(nIdle - dRank + nDonors - 1) / nDonors) : 0;
              const int sAvail  = __shfl_sync(FULL,avail,src);
              const bool thief  = !active && myK < sAvail;
              // ray state of the donor
              const int  sOwner = __shfl_sync(FULL,owner,src);
              const int  sRay   = __shfl_sync(FULL,rayID,src);
              const impl_vec_t sWOrg = TWO_LEVEL ? shflVec(worldOrg,src) : impl_vec_t();
              const impl_vec_t sWDir = TWO_LEVEL ? shflVec(worldDir,src) : impl_vec_t();
              const impl_vec_t sOrg  = shflVec(ray.origin,src);
              const impl_vec_t sDir  = shflVec(ray.direction,src);
              const impl_scalar_t sTMin = __shfl_sync(FULL,ray.tMin,src);
              const impl_scalar_t sTMax = __shfl_sync(FULL,ray.tMax,src);
              const int  sInBlas = __shfl_sync(FULL,(int)inBlas,src);
              const int  sBase   = __shfl_sync(FULL,blasStackBase,src);
              const int  sBottom = __shfl_sync(FULL,stackBottom,src);
              const int  sInst   = __shfl_sync(FULL,curInst,src);
              const WideNode *sNodes = shflPtr(nodes_,src);
              const TriVerts *sTris  = shflPtr(tris_,src);
              const TriMeta  *sMeta  = shflPtr(meta_,src);
              // the entries themselves, one round per entry index
              const int kMax = (nIdle + nDonors - 1) / nDonors;
              WideRef e = { 0, 0 }; impl_scalar_t eDist = 0.;
              for (int k=0;k<kMax;k++) {
                // (index clamped: the compiler may speculate these loads)
                const int idx = min(stackBottom + k,(int)STACK_DEPTH-1);
                const WideRef       ek = refStack[idx];
                const impl_scalar_t dk = distStack[idx];
                const unsigned o = __shfl_sync(FULL,ek.offset,src);
                const unsigned c = __shfl_sync(FULL,ek.count,src);
                const impl_scalar_t d = __shfl_sync(FULL,dk,src);
                if (myK == k) { e.offset = o; e.count = c; eDist = d; }
              }
              if (nGive > 0) {
                stackBottom += nGive;
                if (TWO_LEVEL && inBlas && blasStackBase < stackBottom)
                  blasStackBase = stackBottom;
                if (stackPtr == stackBottom) {
                  // gave everything away: reclaim the stack space
                  stackPtr = stackBottom = 0;
                  if (TWO_LEVEL && inBlas) blasStackBase = 0;
                }
              }
              if (thief) {
                // two-level: entries below the donor's blas base are
                // instance-level entries, traced with the world ray
                const bool tlasEntry
                  = TWO_LEVEL && (!sInBlas || sBottom + myK < sBase);
                active = true; owner = sOwner; rayID = sRay;
                if (TWO_LEVEL) { worldOrg = sWOrg; worldDir = sWDir; }
                curInst = sInst;
                if (tlasEntry) {
                  ray = impl_ray_t(sWOrg,sWDir,sTMin,sTMax);
                  nodes_ = p.tlasNodes; inBlas = false;
                } else {
                  ray = impl_ray_t(sOrg,sDir,sTMin,sTMax);
                  nodes_ = sNodes; tris_ = sTris; meta_ = sMeta; inBlas = true;
                }
                slab.set(ray.origin,ray.direction);
                blasStackBase = 0;
                hitIdx = -1;
                stackPtr = stackBottom = 0;
                leafBegin = leafEnd = 0;
                node = e; nodeDist = eDist;
                nodeValid = eDist <= cullBound(ray.tMax);
                postponeLeaf();
              }
            }
          }
          while (true) {
            const bool searching = active && nodeValid && leafBegin == leafEnd;
            if (!__any_sync(FULL,searching)) break;
            if (p.leafBreak < 32
                && __popc(__ballot_sync(FULL,leafBegin < leafEnd)) >= p.leafBreak)
              break;
            const bool instLeaf = TWO_LEVEL && !inBlas && node.count != 0;
            const bool inner = active && nodeValid && (node.count == 0 || instLeaf);
            if (!inner) continue;
            if (TWO_LEVEL && instLeaf) {
              // enter the instance's blas
              curInst = (int)node.offset;
              const InstanceGroup::InstancedObjectDD inst
                = p.instances[curInst];
              if (inst.hasXfm) {
                const impl_affine_t xfm = p.worldToObjectXfms[curInst];
                ray.origin    = xfmPoint(xfm,worldOrg);
                ray.direction = xfmVector(xfm,worldDir);
                slab.set(ray.origin,ray.direction);
              }
              nodes_ = inst.group.triBVH.wideNodes;
              tris_  = inst.group.triBVH.tris;
              meta_  = inst.group.triBVH.meta;
              inBlas = true;
              blasStackBase = stackPtr;
              node = { 0, 0 };
              // (no 'continue': test the blas root's children right away,
              // together with the lanes doing a regular step)
            }
            // ---- inner wide node: four slab tests
            const WideNode *N = nodes_ + node.offset;
            const double4 *drows = (const double4 *)N->planes;
            auto row = [&](int r) -> double4 { return drows[r]; };
            const double4 nx = row(slab.nearRow(0)), fx = row(slab.farRow(0));
            const double4 ny = row(slab.nearRow(1)), fy = row(slab.farRow(1));
            const double4 nz = row(slab.nearRow(2)), fz = row(slab.farRow(2));
            const impl_vec_t rcpFar = slab.farScale();
            const impl_vec_t &sorg = slab.origin(ray.origin);
            const uint4 cOfs = *(const uint4*)N->offset;
            const uint4 cCnt = *(const uint4*)N->count;
            double  key[4], dist[4];
            WideRef ref[4] = { {cOfs.x,cCnt.x},{cOfs.y,cCnt.y},
                               {cOfs.z,cCnt.z},{cOfs.w,cCnt.w} };
            const double nxs[4] = {nx.x,nx.y,nx.z,nx.w}, fxs[4] = {fx.x,fx.y,fx.z,fx.w};
            const double nys[4] = {ny.x,ny.y,ny.z,ny.w}, fys[4] = {fy.x,fy.y,fy.z,fy.w};
            const double nzs[4] = {nz.x,nz.y,nz.z,nz.w}, fzs[4] = {fz.x,fz.y,fz.z,fz.w};
            int numHit = 0;
            const double tMaxCull = cullBound(ray.tMax);
#pragma unroll
            for (int c=0;c<4;c++) {
              const double tnx = (nxs[c] - sorg.x) * slab.rcpDir.x;
              const double tfx = (fxs[c] - sorg.x) * rcpFar.x;
              const double tny = (nys[c] - sorg.y) * slab.rcpDir.y;
              const double tfy = (fys[c] - sorg.y) * rcpFar.y;
              const double tnz = (nzs[c] - sorg.z) * slab.rcpDir.z;
              const double tfz = (fzs[c] - sorg.z) * rcpFar.z;
              const double tin  = fastMax(fastMax(fastMax(ray.tMin,tnx),tny),tnz);
              const double tout = fastMin(fastMin(fastMin(tMaxCull,tfx),tfy),tfz);
              const bool hit = tin <= tout;
              // visit order: by the box's mid-point along the ray
              // (more robust than entry distance when big boxes
              // overlap); culling always uses the entry distance
              dist[c] = tin;
              key[c]  = hit ? tin+tout : CUBQL_INF;
              numHit += hit;
            }
            // sort children by their key (misses sort to the end)
            cswap(key[0],dist[0],ref[0],key[1],dist[1],ref[1]);
            cswap(key[2],dist[2],ref[2],key[3],dist[3],ref[3]);
            cswap(key[0],dist[0],ref[0],key[2],dist[2],ref[2]);
            cswap(key[1],dist[1],ref[1],key[3],dist[3],ref[3]);
            cswap(key[1],dist[1],ref[1],key[2],dist[2],ref[2]);
            if (numHit == 0) {
              pop();
            } else {
              // push all but the nearest, farthest first
              if (stackPtr + numHit - 1 > STACK_DEPTH && stackBottom > 0) {
                // (rare) compact away the entries given to helper lanes
                for (int i=stackBottom;i<stackPtr;i++) {
                  refStack[i-stackBottom]  = refStack[i];
                  distStack[i-stackBottom] = distStack[i];
                }
                stackPtr -= stackBottom;
                if (TWO_LEVEL && inBlas) blasStackBase -= stackBottom;
                stackBottom = 0;
              }
              if (stackPtr + numHit - 1 <= STACK_DEPTH) {
#pragma unroll
                for (int c=1;c<4;c++)
                  if (c < numHit) {
                    const int slot = stackPtr + numHit - 1 - c;
                    refStack[slot]  = ref[c];
                    distStack[slot] = dist[c];
                  }
                stackPtr += numHit - 1;
              }
              node = ref[0];
              nodeDist = dist[0];
            }
            postponeLeaf();
          }

          // postponed leaves, one triangle per lane per iteration
          while (true) {
            const bool hasLeaf = leafBegin < leafEnd;
            if (!__any_sync(FULL,hasLeaf)) break;
            if (!hasLeaf) continue;
            impl_scalar_t t, u, v;
            // also find triangles at exactly tMax ...
            const impl_scalar_t tm = ray.tMax;
            bool triHit = intersectTri<!TWO_LEVEL,true>(tris_[leafBegin],ray,p.flags,t,u,v);
            if (triHit && t == tm) {
              // ... and keep one only if it wins the tie: against our own
              // hit by key; else tMax is either another lane's hit (keep
              // it, the lanes' hits get compared by key at the end) or
              // the ray's own (exclusive) tMax
              triHit = tieWins(meta_,leafBegin,TWO_LEVEL ? curInst : 0,
                               hitIdx >= 0 && hitT == tm,hitMeta,hitIdx,
                               TWO_LEVEL ? hitInst : 0,tm,p.rays,rayID);
            }
            if (triHit) {
              ray.tMax = t; hitT = t; hitIdx = leafBegin; hit_u = u; hit_v = v;
              hitInst = curInst; hitMeta = meta_;
            }
            if (++leafBegin == leafEnd) {
              if (!nodeValid) pop(); // was waiting to leave its blas
              else if (nodeDist > cullBound(ray.tMax)) pop();
              postponeLeaf();
            }
          }

          if (p.steal && !tailMode) {
            // a warp whose lanes are all busy never gets back to fetching
            // rays: check every now and then whether all rays are handed
            // out (the counter value gets used a round after it was
            // loaded, so its latency stays off the critical path)
            tailMode = __shfl_sync(FULL,polledCounter,0) >= numRays;
            if (lane == 0 && (++tailPoll & 15) == 0)
              polledCounter = *(volatile int *)rayCounter;
          }
          const bool done = active && !nodeValid && leafBegin == leafEnd;
          if (tailMode && __any_sync(FULL,active && owner != lane)) {
            // some rays are worked on by several lanes: a ray is done
            // once all its lanes are, and its hit is the closest of theirs
            const unsigned grp = matchAnyFull(active ? owner : 32+lane);
            const unsigned doneMask = __ballot_sync(FULL,done);
            const bool groupDone = active && (doneMask & grp) == grp;
            if (active && owner == lane) groupT[lane] = ~0ull;
            __syncwarp();
            const bool hasHit = active && hitIdx >= 0;
            if (hasHit) atomicMin(&groupT[owner],orderedBits(hitT));
            __syncwarp();
            const unsigned long long best = active ? groupT[owner] : 0ull;
            __syncwarp();
            // several lanes at the closest distance: lowest key wins
            const bool isBest = hasHit && orderedBits(hitT) == best;
            const unsigned long long myKey
              = isBest ? tieKey(TWO_LEVEL ? hitInst : 0,hitMeta[hitIdx].refID) : ~0ull;
            if (active && owner == lane) groupT[lane] = ~0ull;
            __syncwarp();
            if (isBest) atomicMin(&groupT[owner],myKey);
            __syncwarp();
            const unsigned long long bestKey = active ? groupT[owner] : 0ull;
            __syncwarp();
            const unsigned cand = __ballot_sync(FULL,isBest && myKey == bestKey) & grp;
            const int win = (active && cand) ? __ffs(cand)-1 : lane;
            const int wIdx  = __shfl_sync(FULL,hitIdx,win);
            const int wInst = __shfl_sync(FULL,hitInst,win);
            const TriMeta *wMeta = shflPtr(hitMeta,win);
            impl_scalar_t wu = __shfl_sync(FULL,hit_u,win);
            impl_scalar_t wv = __shfl_sync(FULL,hit_v,win);
            const impl_scalar_t wt = __shfl_sync(FULL,hitT,win);
            if (groupDone && owner == lane) {
              writeHit(p.hits,rayID,wMeta,wIdx,TWO_LEVEL ? wInst : p.instID,wt,wu,wv);
            }
            if (groupDone) { active = false; owner = lane; }
          } else if (done) {
            if (TWO_LEVEL)
              writeHit(p.hits,rayID,hitMeta,hitIdx,hitInst,ray.tMax,hit_u,hit_v);
            else
              writeHit(p.hits,rayID,meta_,hitIdx,p.instID,ray.tMax,hit_u,hit_v);
            active = false;
          }
          if (__popc(__ballot_sync(FULL,active)) < FETCH_BELOW) break;
        }
      }
    }

    #undef groupT

#endif

#ifndef DPRT_OMP
    /*! launches a persistent kernel with as many blocks as can be
        resident at the same time */
    template<int BS, typename KernelT, typename... Args>
    static void launchPersistent(KernelT kernel, int *d_counter, Args... args)
    {
      // (cached per kernel and device)
      static std::map<std::pair<const void*,int>,int> numBlocksCache;
      int dev;
      cudaGetDevice(&dev);
      int &numBlocks = numBlocksCache[{(const void*)kernel,dev}];
      if (numBlocks == 0) {
        int numSMs, perSM;
        cudaDeviceGetAttribute(&numSMs,cudaDevAttrMultiProcessorCount,dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM,kernel,BS,0);
        numBlocks = numSMs*std::max(perSM,1);
      }
      cudaMemsetAsync(d_counter,0,sizeof(int));
      kernel<<<numBlocks,BS>>>(args...,d_counter);
    }

    /*! wide trace: 128 threads per block, 4 blocks per SM (128
        registers), warps fetch new rays once fewer than 16 lanes are
        busy; two-level traversal benefits from processing leaves
        earlier, its lanes' work being much more irregular */
    template<bool TWO_LEVEL>
    static void launchWide(WideTraceParams params, int *d_counter)
    {
      params.leafBreak = TWO_LEVEL ? 8 : 20;
      params.steal = true;
      launchPersistent<128>(g_traceWide<TWO_LEVEL,128,4,16>,d_counter,params);
    }

    static void launchSingleLevel(TriBVH bvh, int instID,
                                  DPRTRay *d_rays, DPRTHit *d_hits,
                                  int numRays, uint64_t flags,
                                  bool skipInactive, int *d_counter)
    {
      WideTraceParams params = {};
      params.bvh = bvh; params.instID = instID;
      params.rays = d_rays; params.hits = d_hits; params.numRays = numRays;
      params.flags = flags; params.skipInactiveRays = skipInactive;
      launchWide<false>(params,d_counter);
    }
#endif

    void InstanceGroup::traceRays(DPRTRay *d_rays,
                                  DPRTHit *d_hits,
                                  int numRays,
                                  uint64_t flags)
    {
      bool forceInstances = false;
      
      if (!forceInstances && numInstances == 1 && !hasAnyActualTransform) {
#if DPRT_OMP
# pragma omp target device(context->gpuID)
# pragma omp teams distribute parallel for
        for (int i=0;i<numRays;i++)
          g_traceRays_noInstances(Kernel{i},
                                  getDD(),
                                  d_rays,d_hits,numRays,
                                  flags,
                                  dprt_dbg_rayID);
#else
        launchSingleLevel(firstGroupTriBVH,0,d_rays,d_hits,numRays,
                          flags,false,d_rayCounter);
        cudaDeviceSynchronize();
#endif
      } else {
#if DPRT_OMP
# pragma omp target device(context->gpuID)
# pragma omp teams distribute parallel for
        for (int i=0;i<numRays;i++)
          g_traceRays_twoLevel(Kernel{i},
                               getDD(),
                               d_rays,d_hits,numRays,
                               flags,
                               dprt_dbg_rayID);
#else
        if (isFlattened) {
          // all instances merged into one bvh
          TriBVH flat = { flatBVH.nodes, d_flatTris, d_flatTriMeta, flatWide.nodes };
          launchSingleLevel(flat,-1,d_rays,d_hits,numRays,flags,true,
                            d_rayCounter);
        } else {
          WideTraceParams params = {};
          params.tlasNodes = tlasWide.nodes;
          params.instances = d_instanceDDs;
          params.worldToObjectXfms = d_worldToObjectXfms;
          params.rays = d_rays; params.hits = d_hits; params.numRays = numRays;
          params.flags = flags; params.skipInactiveRays = true;
          launchWide<true>(params,d_rayCounter);
        }
        cudaDeviceSynchronize();
#endif
      }
    }      
  }
}

