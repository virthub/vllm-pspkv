import torch,torch_npu
from pathlib import Path
import json

torch.npu.set_device(0)
torch.ops.load_library('/assets/libpspkv-pair-probe.so')
results=[]
for rows in (2,4,8):
 for dtype in (torch.float16,torch.int8):
  torch.manual_seed(137)
  make=lambda shape:(torch.randint(-127,128,shape,dtype=dtype,device='npu') if dtype==torch.int8 else torch.randn(shape,device='npu',dtype=dtype)*.2)
  q=make((1,2,rows,128));k=make((1,2,128,128));v=make(k.shape);p=make(q.shape)
  pq=q.reshape(1,2*rows,128).contiguous();pp=torch.zeros(1,2*rows,256,dtype=dtype,device='npu');pp[:,:rows,:128].copy_(p[:,0]);pp[:,rows:,128:].copy_(p[:,1]); rd=torch.int32 if dtype==torch.int8 else torch.float32
  expected=(q.cpu().float()@k.cpu().float().transpose(-1,-2),p.cpu().float()@v.cpu().float())
  for paired in (False,True):
   s=torch.empty(q.shape,dtype=rd,device='npu');o=torch.empty_like(s)
   torch.ops.pspkv_pair_probe.products(q,k,v,p,pq,pp,s,o,paired);torch.npu.synchronize()
   for index,result in enumerate((s.cpu().float(),o.cpu().float())):
    error=(result-expected[index]).abs();r=dict(rows=rows,dtype=str(dtype),paired=paired,operand=('QK','PV')[index],errors_per_page=error.amax((0,2,3)).tolist())
    if error.max()>.01:
     torch.save(dict(q=q.cpu(),k=k.cpu(),v=v.cpu(),p=p.cpu(),s=s.cpu(),o=o.cpu()),'/results/fail-'+str(rows)+'-'+str(dtype)+'-'+str(paired)+'.pt')
     if index==0:
      cross=q.cpu().float().reshape(2*rows,128)@k.cpu().float()[0,1].T
      r['second_page_best_query_rows']=[(cross-result[0,1,h]).abs().amax(-1).argmin().item() for h in range(rows)]
      r['second_page_best_errors']=[(cross-result[0,1,h]).abs().amax(-1).min().item() for h in range(rows)]
    print(r,flush=True);results.append(r)
Path('/results/debug-summary.json').write_text(json.dumps(results,indent=2))
