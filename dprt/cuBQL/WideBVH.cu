// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "dprt/cuBQL/WideBVH.h"
#include <vector>

namespace dprt {
  namespace cubql_cuda {

    using bin_node_t = typename impl_bvh_t::Node;

    struct CollapseItem {
      uint32_t binNode;
      uint32_t wideNode;
    };

    __global__ void g_collapseLevel(const bin_node_t *binNodes,
                                    const uint32_t   *primIDs,
                                    WideNode         *wideNodes,
                                    const CollapseItem *in,
                                    int                 numIn,
                                    CollapseItem       *out,
                                    int                *numOut,
                                    uint32_t           *numWideNodes)
    {
      const int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numIn) return;
      const CollapseItem item = in[tid];
      // (outward rounding when planes are stored in float)
      auto planeDown = [](double d) -> wide_plane_t {
        return wide_plane_t(d);
      };
      auto planeUp = [](double d) -> wide_plane_t {
        return wide_plane_t(d);
      };
      // writes child slot i of wide node 'wn' from binary node 'bin'
      // (-1: unused slot)
      auto writeChild = [&](WideNode &wn, int i, int64_t bin) {
        if (bin < 0) {
          for (int a=0;a<3;a++) {
            wn.planes[0][a][i] = +CUBQL_INF;
            wn.planes[1][a][i] = -CUBQL_INF;
          }
          wn.offset[i] = 0;
          wn.count[i]  = 0;
          return;
        }
        const bin_node_t c = binNodes[bin];
        wn.planes[0][0][i] = planeDown(c.bounds.lower.x);
        wn.planes[0][1][i] = planeDown(c.bounds.lower.y);
        wn.planes[0][2][i] = planeDown(c.bounds.lower.z);
        wn.planes[1][0][i] = planeUp(c.bounds.upper.x);
        wn.planes[1][1][i] = planeUp(c.bounds.upper.y);
        wn.planes[1][2][i] = planeUp(c.bounds.upper.z);
        if (c.admin.count != 0) {
          wn.count[i]  = (uint32_t)c.admin.count;
          wn.offset[i] = primIDs
            ? primIDs[c.admin.offset]
            : (uint32_t)c.admin.offset;
        } else {
          const uint32_t w = atomicAdd(numWideNodes,1u);
          wn.count[i]  = 0;
          wn.offset[i] = w;
          out[atomicAdd(numOut,1)] = { (uint32_t)bin, w };
        }
      };

      const bin_node_t self = binNodes[item.binNode];
      WideNode wn;
      {
        // exactly two binary levels: slots (2g,2g+1) are the children of
        // the binary node's g'th child (or that child itself, if a leaf)
        uint32_t groupNode[2];
        int numGroups = 0;
        if (self.admin.count != 0) groupNode[numGroups++] = item.binNode;
        else {
          groupNode[numGroups++] = (uint32_t)self.admin.offset+0;
          groupNode[numGroups++] = (uint32_t)self.admin.offset+1;
        }
        uint32_t slotNode[WIDE_BVH_WIDTH];
        bool     slotUsed[WIDE_BVH_WIDTH] = { false,false,false,false };
        for (int g=0;g<2;g++) {
          if (g >= numGroups) continue;
          const bin_node_t gn = binNodes[groupNode[g]];
          if (gn.admin.count != 0) {
            slotNode[2*g] = groupNode[g]; slotUsed[2*g] = true;
          } else {
            slotNode[2*g+0] = (uint32_t)gn.admin.offset+0; slotUsed[2*g+0] = true;
            slotNode[2*g+1] = (uint32_t)gn.admin.offset+1; slotUsed[2*g+1] = true;
          }
        }
        for (int i=0;i<WIDE_BVH_WIDTH;i++)
          writeChild(wn,i,slotUsed[i] ? (int64_t)slotNode[i] : -1);
        wideNodes[item.wideNode] = wn;
      }
    }

    WideBVH collapseToWide(const impl_bvh_t &bvh, bool resolvePrimIDs)
    {
      CUBQL_CUDA_SYNC_CHECK();
      // every wide node consumes at least one binary inner node, plus
      // one for a leaf-only root
      const uint32_t maxWide = bvh.numNodes/2+2;
      WideBVH wide;
      cudaMalloc((void**)&wide.nodes,maxWide*sizeof(WideNode));
      CollapseItem *d_queue[2];
      cudaMalloc((void**)&d_queue[0],maxWide*sizeof(CollapseItem));
      cudaMalloc((void**)&d_queue[1],maxWide*sizeof(CollapseItem));
      int      *d_numOut;
      uint32_t *d_numWide;
      cudaMalloc((void**)&d_numOut,sizeof(int));
      cudaMalloc((void**)&d_numWide,sizeof(uint32_t));

      CollapseItem root = { 0u, 0u };
      uint32_t one = 1;
      cudaMemcpy(d_queue[0],&root,sizeof(root),cudaMemcpyDefault);
      cudaMemcpy(d_numWide,&one,sizeof(one),cudaMemcpyDefault);
      int numIn = 1, cur = 0;
      while (numIn > 0) {
        cudaMemset(d_numOut,0,sizeof(int));
        g_collapseLevel<<<divRoundUp(numIn,128),128>>>
          (bvh.nodes,resolvePrimIDs ? bvh.primIDs : nullptr,
           wide.nodes,d_queue[cur],numIn,d_queue[1-cur],d_numOut,d_numWide);
        cudaMemcpy(&numIn,d_numOut,sizeof(int),cudaMemcpyDefault);
        cur = 1-cur;
      }
      cudaMemcpy(&wide.numNodes,d_numWide,sizeof(uint32_t),cudaMemcpyDefault);
      cudaFree(d_queue[0]);
      cudaFree(d_queue[1]);
      cudaFree(d_numOut);
      cudaFree(d_numWide);
      CUBQL_CUDA_SYNC_CHECK();
      return wide;
    }

    void freeWide(WideBVH &wide)
    {
      cudaFree(wide.nodes);
      wide.nodes = 0;
      wide.numNodes = 0;
    }

  }
}
