from __future__ import annotations
import copy
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
from redesigned.common import BASELINE, seed_all, atomic_checkpoint
from redesigned.models import CSA, Head, TinyBackbone, VARIANTS
from redesigned.losses import Competence, compute_loss, masked_ce
from redesigned.data import audit_splits, illumination, motion, transform
from redesigned.evaluate import prediction_metrics, summarize

@pytest.fixture(autouse=True)
def small_threads():
    torch.set_num_threads(2); seed_all(42)

def model(variant='revised', **kwargs):
    return CSA({'variant': variant, 'backbone': 'tiny', 'context_sizes': [3, 3, 3], **kwargs})

def batch():
    return torch.randn(4, 3, 32, 32), torch.tensor([[1.,0,1],[0,1,0],[1,1,0],[0,0,1]]), torch.tensor([[0,1,2],[-1,-1,-1],[1,-1,0],[2,2,1]])

def nonzero(module):
    return any(p.grad is not None and torch.count_nonzero(p.grad) for p in module.parameters())

@pytest.mark.parametrize('variant', VARIANTS)
def test_variants_shapes_backward(variant):
    m=model(variant); x,y,c=batch(); o=m(x); e=m.num_experts
    assert o['logits'].shape == (4,3) and o['expert_logits'].shape == (4,e,3)
    assert o['expert_features'].shape == (4,e,32)
    torch.testing.assert_close(o['routing'].sum(1), torch.ones(4))
    table=Competence([3,3,3],e); loss,parts,r=compute_loss(m,o,y,c,torch.ones(3),table,3,{})
    assert torch.isfinite(loss); loss.backward()
    assert nonzero(m.backbone) and nonzero(m.fused_head)
    for expert in m.experts: assert nonzero(expert)
    m.eval(); out=m(x)
    expected=m.fused_head((out['routing'][:,:,None]*out['expert_features']).sum(1))
    torch.testing.assert_close(out['logits'],expected)
    torch.testing.assert_close(out['logits'].sigmoid(),m.inference(x)[0])

@pytest.mark.parametrize('variant,router_grad', [('revised',True),('decoupled',False),('original',True),('corrected',True)])
def test_fused_gradient_paths(variant, router_grad):
    m=model(variant); x,y,c=batch(); o=m(x)
    F.binary_cross_entropy_with_logits(o['logits'],y).backward()
    assert nonzero(m.router) == router_grad
    assert nonzero(m.backbone)
    assert all(nonzero(e) for e in m.experts)
    assert all(not nonzero(h) for h in m.object_heads)

@pytest.mark.parametrize('detach', [False,True])
def test_router_teacher_gradient_isolated(detach):
    m=model(detach_router_input=detach); x,y,c=batch(); o=m(x)
    q=torch.tensor([.2,.3,.5]).expand(4,-1)
    loss=-(q*o['gate_logits'].log_softmax(-1)).sum(1).mean(); loss.backward()
    assert nonzero(m.router) and nonzero(m.backbone) == (not detach)
    assert all(not nonzero(e) for e in m.experts)

@pytest.mark.parametrize('term,expected', [('context',(True,True,False,False)), ('dense_expert',(True,True,False,False)),
    ('balance',(True,False,True,False)), ('diversity',(True,True,False,False)),
    ('specialization',(True,True,False,False)), ('router_teacher',(True,False,True,False))])
def test_loss_component_paths(term,expected):
    m=model('original' if term=='diversity' else 'revised'); x,y,c=batch(); o=m(x)
    loss,parts,r=compute_loss(m,o,y,c,torch.ones(3),Competence([3]*3,3),3,{})
    parts[term].backward()
    actual=(bool(nonzero(m.backbone)),any(nonzero(e) for e in m.experts),bool(nonzero(m.router)),bool(nonzero(m.fused_head)))
    assert actual == expected


def test_masks_and_normalization():
    logits=torch.randn(4,3,requires_grad=True); c=torch.tensor([1,-1,2,-1])
    torch.testing.assert_close(masked_ce(logits,c),F.cross_entropy(logits[[0,2]],torch.tensor([1,2])))
    loss=masked_ce(logits,torch.full((4,),-1)); loss.backward()
    assert loss.item()==0 and logits.grad.abs().sum()==0


def test_assignment_lag_missing_and_gradient():
    table=Competence([3]*3,3); risks=torch.tensor([[.1,.5,.9],[.9,.2,.1]],requires_grad=True); contexts=torch.tensor([[0,-1,2],[-1,-1,-1]])
    q=table.target(risks,contexts); assert not q.requires_grad
    assert q[0,0]>q[0,1]>q[0,2] and q[1,2]>q[1,1]>q[1,0]
    before=table.lookup(contexts).clone(); table.accumulate(risks,contexts)
    torch.testing.assert_close(table.lookup(contexts),before)
    table.finish_epoch(); assert not torch.equal(table.lookup(contexts),before)
    torch.testing.assert_close(table.lookup(contexts)[1],risks.detach().mean(0))
    gate=torch.zeros(2,3,requires_grad=True); loss=-(q*gate.log_softmax(-1)).sum(-1).mean(); loss.backward()
    torch.testing.assert_close(gate.grad,(gate.softmax(-1).detach()-q)/2)
    assert risks.grad is None


def test_uniform_target_limitation_explicit():
    table=Competence([3]*3,3); q=table.target(torch.ones(2,3),torch.full((2,3),-1))
    torch.testing.assert_close(q,torch.ones_like(q)/3)
    gate=torch.zeros(2,3,requires_grad=True); (-(q*gate.log_softmax(-1)).sum(1).mean()).backward()
    assert gate.grad.abs().max()<1e-7


def test_metrics_and_safe_checkpoint(tmp_path):
    y=np.array([[1,0,1],[0,1,0],[1,0,0],[0,1,1]])
    p=np.array([[.8,.2,.7],[.3,.7,.2],[.4,.8,.1],[.1,.9,.4]])
    m=prediction_metrics(y,p)
    assert m['macro_f1']==pytest.approx(f1_score(y,p>=.5,average='macro'))
    assert m['map']==pytest.approx(average_precision_score(y,p,average='macro'))
    assert m['macro_auroc']==pytest.approx(roc_auc_score(y,p,average='macro'))
    assert prediction_metrics(np.zeros((4,3)),p)['macro_auroc'] is None
    model1=model(); path=tmp_path/'test.pt'; atomic_checkpoint(path,{'model':model1.state_dict(),'metrics':m})
    saved=torch.load(path,weights_only=True); model2=model(); model2.load_state_dict(saved['model']); x,y,c=batch(); model1.eval(); model2.eval()
    torch.testing.assert_close(model1(x)['logits'],model2(x)['logits'])
    assert prediction_metrics(np.zeros((2,3)),np.ones((2,3)))['macro_ece']==pytest.approx(1.)


def test_split_integrity_and_context_rules():
    row={'id':'a','path':'/a','labels':[0,1,0],'contexts':[-1,0,2]}
    splits={s:[{**row,'id':s,'path':'/'+s}] for s in ('train','val','test')}
    audit_splits(splits,[3,3,3])
    with pytest.raises(ValueError): audit_splits({**splits,'val':splits['train']},[3]*3)
    with pytest.raises(ValueError): audit_splits({**splits,'train':splits['train']*2},[3]*3)
    with pytest.raises(ValueError): audit_splits({**splits,'train':[{**row,'contexts':[3,0,0]}]},[3]*3)
    assert motion(None) is None and motion(-1) == 'stopped' and motion(float('nan')) is None
    assert [motion(x) for x in [0,.49,.5,7.99,8]]==['stopped','stopped','urban','urban','fast']
    assert illumination(1536608156270482,'boston-seaport')=='day'
    assert illumination(1536608156270482,'unknown') is None


def test_deterministic_eval_and_initialization():
    from PIL import Image
    im=Image.fromarray(np.arange(300*400*3,dtype=np.uint8).reshape(300,400,3)); tf=transform(False)
    torch.testing.assert_close(tf(im),tf(im)); assert tf(im).shape==(3,224,224)
    seed_all(12); a=model(); seed_all(12); b=model()
    for x,y in zip(a.parameters(),b.parameters()): torch.testing.assert_close(x,y)

@pytest.mark.parametrize('dataset,source', [('bdd100k','BDD100k/scripts/bdd100k_moe_train.py'),('nuimages','Nuimages/Scripts/nuimages_moe_train.py')])
def test_verified_source_reference_equivalence(dataset,source):
    name='legacy_'+dataset; spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[1]/'reference_sources'/source)
    legacy=importlib.util.module_from_spec(spec); sys.modules[name]=legacy; spec.loader.exec_module(legacy)
    class Stub(nn.Module):
        def __init__(self,*a,**k): super().__init__(); self.backbone=TinyBackbone(); self.out_dim=32
        def forward(self,x): return self.backbone(x)
    legacy.SharedBackbone=Stub
    old=legacy.ConditionMoEModel('tiny',3,3,3,pretrained=False)
    new=model('original'); new.backbone.load_state_dict(old.backbone.backbone.state_dict())
    for e,slot in enumerate(('weather','scene','time')):
        new.experts[e].load_state_dict(getattr(old,slot+'_expert').state_dict())
        new.context_heads[e]=copy.deepcopy(getattr(old,slot+'_head'))
        new.object_heads[e]=copy.deepcopy(getattr(old,'obj_head_'+slot))
    new.router=copy.deepcopy(old.router); new.fused_head=copy.deepcopy(old.fused_obj_head)
    old.eval();new.eval();x,y,c=batch(); a=old(x); b=new(x)
    torch.testing.assert_close(a['obj_fused_logits'],b['logits']); torch.testing.assert_close(a['alpha'],b['routing'])
    bb={'objects':y}
    for j,slot in enumerate(('weather','scene','time')): bb[slot+'_id']=c[:,j];bb[slot+'_mask']=(c[:,j]>=0).float()
    for stage in ('stage1','stage2','stage3'):
        oldloss,_=legacy.compute_losses({'stage1':'stage1_condition','stage2':'stage2_experts_obj','stage3':'stage3_moe'}[stage],a,bb,torch.ones(3),torch.device('cpu'))
        newloss,_,_=compute_loss(new,b,y,c,torch.ones(3),Competence([3]*3,3),1,{'stage':stage})
        torch.testing.assert_close(oldloss,newloss)
    old.zero_grad(); F.binary_cross_entropy_with_logits(a['obj_fused_logits'],y).backward(); assert nonzero(old.router)

@pytest.mark.parametrize('experts',[2,4])
def test_expert_count_generalization(experts):
    m=model(num_experts=experts);x,y,c=batch();out=m(x)
    table=Competence([3]*3,experts); loss,parts,r=compute_loss(m,out,y,c,torch.ones(3),table,3,{})
    loss.backward(); assert out['routing'].shape==(4,experts)
    assert all(nonzero(expert) for expert in m.experts)


def test_original_stages_leave_unused_router_without_grad():
    m=model('original');x,y,c=batch();out=m(x)
    loss,_,_=compute_loss(m,out,y,c,torch.ones(3),Competence([3]*3,3),1,{'stage':'stage1'})
    loss.backward()
    assert all(p.grad is None for p in m.router.parameters())
    assert all(p.grad is None for p in m.fused_head.parameters())


def test_exclusion_uniform_and_routing_diagnostics():
    from redesigned.evaluate import collect
    m=model();x,y,c=batch()
    # Test a saturated gate; softmax over remaining logits must remain finite.
    with torch.no_grad():
        m.router.net[-1].weight.zero_(); m.router.net[-1].bias.copy_(torch.tensor([1000.,0.,-1000.]))
    arrays=collect(m,[{'image':x,'labels':y,'contexts':c,'id':['a','b','c','d']}],torch.device('cpu'))
    assert np.isfinite(arrays['excluded_probabilities']).all()
    info={'context_names':['a','b','c'],'context_maps':[{str(i):i for i in range(3)}]*3}
    metrics=summarize(arrays,info,min_support=1)
    assert len(metrics['exclusions'])==3 and 'uniform_feature_fusion' in metrics
    assert metrics['prediction']['bce']>=0


def test_epoch_resume_reproduces_training(tmp_path, monkeypatch):
    import redesigned.train as training
    import redesigned.export as exporting
    from redesigned.common import save_json, digest
    from PIL import Image
    rows=[]
    for i in range(8):
        path=tmp_path/f'image{i}.png'; Image.fromarray(np.full((40,48,3),i*30,dtype=np.uint8)).save(path)
        rows.append({'id':str(i),'path':str(path),'labels':[i%2,(i//2)%2,(i//4)%2],'contexts':[i%3,-1,(i+1)%3]})
    splits={'train':rows,'val':rows,'test':rows}
    info={'dataset':'bdd100k','context_sizes':[3,3,3],'classes':['car','pedestrian','traffic_sign'],
          'audit':{'partition_hashes':{k:digest(v) for k,v in splits.items()}}}
    monkeypatch.setattr(training,'load_manifest',lambda _: (info,splits))
    def fake_export(checkpoint, output):
        Path(output).mkdir();save_json(Path(output)/'COMPLETED.json',{'fixture_only':True})
    monkeypatch.setattr(exporting,'export_bundle',fake_export)
    cfg=training.resolved_config(Path(__file__).parents[1]/'configs/base.json','bdd100k','revised',42,True)
    cfg['image_size']=32
    uninterrupted=tmp_path/'uninterrupted'; interrupted=tmp_path/'interrupted'
    training.train(cfg,'fixture',uninterrupted,'cpu')
    real_save=training.atomic_checkpoint
    def interrupt_after_epoch(path,payload):
        real_save(path,payload)
        if Path(path).name=='last.pt' and payload['epoch']==1: raise RuntimeError('Simulated interruption')
    monkeypatch.setattr(training,'atomic_checkpoint',interrupt_after_epoch)
    with pytest.raises(RuntimeError,match='Simulated interruption'): training.train(cfg,'fixture',interrupted,'cpu')
    monkeypatch.setattr(training,'atomic_checkpoint',real_save)
    training.train(cfg,'fixture',interrupted,'cpu',resume=True)
    a=torch.load(uninterrupted/'checkpoints/last.pt',weights_only=True)
    b=torch.load(interrupted/'checkpoints/last.pt',weights_only=True)
    for k in a['model']: torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    for k in a['competence']: torch.testing.assert_close(a['competence'][k],b['competence'][k],rtol=0,atol=0)
    assert a['best']==b['best'] and a['epoch']==b['epoch']==3
