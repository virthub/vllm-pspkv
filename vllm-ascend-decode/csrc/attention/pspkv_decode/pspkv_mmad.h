// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Direct A2 Cube engine. Bounded GM tiles bridge the physically separate
// Vector and Cube memories; neither historical KV nor full scores expand.
// Mode-2 flags are balanced on BOTH Vector subcores, including graph replay.
template <AscendC::HardEvent Event>
__aicore__ inline void MmadFence() {
  AscendC::SetFlag<Event>(0);
  AscendC::WaitFlag<Event>(0);
}

__aicore__ inline void DirectCubeWorker(GM_ADDR lengths, GM_ADDR tables, GM_ADDR scratch,
    uint32_t batch, uint32_t heads, uint32_t kvheads, uint32_t blocks, uint32_t page,
    uint32_t max_pages, uint32_t splits) {
  using namespace AscendC;
  constexpr uint32_t active_m=16;
  TPipe pipe;
  TBuf<TPosition::A1> a1b;
  TBuf<TPosition::B1> b1b;
  TBuf<TPosition::A2> a2b;
  TBuf<TPosition::B2> b2b;
  TBuf<TPosition::CO1> cb;
  pipe.InitBuffer(a1b, 16 * CUBE_TILE * 2);
  pipe.InitBuffer(b1b, CUBE_TILE * 128 * 2);
  pipe.InitBuffer(a2b, 16 * CUBE_TILE * 2);
  pipe.InitBuffer(b2b, CUBE_TILE * 128 * 2);
  pipe.InitBuffer(cb, 16 * CUBE_TILE * 4);
  auto a1 = a1b.Get<half>(), b1 = b1b.Get<half>();
  auto a2 = a2b.Get<half>(), b2 = b2b.Get<half>();
  auto c = cb.Get<float>();
  GlobalTensor<int32_t> lg, bt;
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  bt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
  uint32_t core = GetBlockIdx();
  GM_ADDR bridge = scratch + core * CORE_BYTES;
  GlobalTensor<half> aq, bk, bp, bv;
  GlobalTensor<float> so, oo;
  aq.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + Q_OFF));
  bk.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + K_OFF));
  bv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + V_OFF));
  bp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + P_OFF));
  so.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + S_OFF));
  oo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + O_OFF));
  for (uint32_t job=core; job<batch*kvheads*splits; job+=GetBlockNum()) {
    uint32_t seq=job/(kvheads*splits), sp=job/kvheads%splits;
    int32_t requested=lg.GetValue(seq);
    uint32_t length=(requested<0 || uint64_t(requested)>uint64_t(max_pages)*page) ? 0 : requested;
    uint32_t tiles=(length+CUBE_TILE-1)/CUBE_TILE;
    uint32_t begin=tiles*sp/splits*CUBE_TILE, end=tiles*(sp+1)/splits*CUBE_TILE;
    for (uint32_t start=begin; start<end; start+=CUBE_TILE) {
      // Only Vector dereferences the paged cache. It validates every page
      // before staging and sends zero tiles on error. Cube therefore keeps
      // a fixed, balanced schedule without scalar page-table loads.
      CrossCoreWaitFlag<2, PIPE_MTE2>(0);
      DataCopy(a1, aq, Nd2NzParams(1,active_m,128,0,128,16,1,0));
      DataCopy(b1, bk, Nd2NzParams(1,CUBE_TILE,128,0,128,CUBE_TILE,1,0));
      MmadFence<HardEvent::MTE2_MTE1>();
      LoadData(a2,a1,LoadData2dParams(0,8,1,0,0,false,0));
      // K arrives as [token,channel]; transposed QK uses its NZ blocks
      // directly as the Cube B operand.
      LoadData(b2,b1,LoadData2dParams(0,CUBE_TILE/2,1,0,0,false,0));
      MmadFence<HardEvent::MTE1_M>();
      Mmad(c,a2,b2,MmadParams(active_m,CUBE_TILE,128,0,false,true));
      MmadFence<HardEvent::M_FIX>();
      Fixpipe<float,float,CFG_ROW_MAJOR>(so,c,FixpipeParamsV220(CUBE_TILE,active_m,16,CUBE_TILE,false));
      CrossCoreSetFlag<2, PIPE_FIX>(1);
      CrossCoreWaitFlag<2, PIPE_MTE2>(2);
      MmadFence<HardEvent::M_MTE1>();
      DataCopy(a1,bp,Nd2NzParams(1,active_m,CUBE_TILE,0,CUBE_TILE,16,1,0));
      DataCopy(b1,bv,Nd2NzParams(1,CUBE_TILE,128,0,128,CUBE_TILE,1,0));
      MmadFence<HardEvent::MTE2_MTE1>();
      LoadData(a2,a1,LoadData2dParams(0,CUBE_TILE/16,1,0,0,false,0));
      for (uint32_t k=0;k<CUBE_TILE/16;++k)
        LoadData(b2[k*128*16],b1[k*256],LoadData2dParams(0,8,CUBE_TILE/16,0,0,true,0));
      MmadFence<HardEvent::MTE1_M>();
      MmadFence<HardEvent::FIX_M>();
      Mmad(c,a2,b2,MmadParams(active_m,128,CUBE_TILE,0,false,true));
      MmadFence<HardEvent::M_FIX>();
      Fixpipe<float,float,CFG_ROW_MAJOR>(oo,c,FixpipeParamsV220(128,active_m,16,128,false));
      CrossCoreSetFlag<2, PIPE_FIX>(3);
      MmadFence<HardEvent::FIX_MTE2>();
    }
  }
}

__aicore__ inline void DrainCubeFlags(GM_ADDR lengths, GM_ADDR tables, uint32_t batch, uint32_t kvheads,
    uint32_t blocks, uint32_t page, uint32_t max_pages, uint32_t splits) {
  using namespace AscendC;
  GlobalTensor<int32_t> lg,bt;
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  bt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
  for(uint32_t job=GetBlockIdx()/GetTaskRation();job<batch*kvheads*splits;job+=GetBlockNum()) {
    uint32_t seq=job/(kvheads*splits),sp=job/kvheads%splits;
    int32_t requested=lg.GetValue(seq);
    uint32_t length=(requested<0 || uint64_t(requested)>uint64_t(max_pages)*page)?0:requested;
    uint32_t tiles=(length+CUBE_TILE-1)/CUBE_TILE;
    for(uint32_t start=tiles*sp/splits*CUBE_TILE;start<tiles*(sp+1)/splits*CUBE_TILE;start+=CUBE_TILE) {
      // Mode 2 joins the two AIV senders before waking their paired AIC.
      // The idle subcore must acknowledge both producer phases as well.
      CrossCoreSetFlag<2,PIPE_MTE3>(0);
      CrossCoreWaitFlag<2,PIPE_MTE2>(1);
      CrossCoreSetFlag<2,PIPE_MTE3>(2);
      CrossCoreWaitFlag<2,PIPE_MTE2>(3);
    }
  }
}
