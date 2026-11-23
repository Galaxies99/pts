import numpy as np
import pytest

from pts.libero_timing import PaperExecutor, paper_conditions


def condition(name):
    return next(c for c in paper_conditions() if c['name'] == name)


def prediction(_):
    raw=np.zeros((50,7));raw[:,0]=.1;raw[:,6]=-1
    return raw


def run(name, steps=40):
    engine=PaperExecutor(condition(name));rows=[];actions=[];observations=[]
    def predict(obs):
        observations.append(obs)
        return prediction(obs)
    for tick in range(steps):
        action,info,*_=engine.step(tick,predict,0.)
        rows.append(info);actions.append(action)
    return engine,np.asarray(actions),rows,observations


def test_zero_delay_sync_and_async_have_identical_actions_and_replans():
    a,aa,ra,oa=run('zero_delay__sync_1x')
    b,bb,rb,ob=run('zero_delay__async_1x')
    np.testing.assert_array_equal(aa,bb)
    assert oa==ob==[0,8,16,24,32]
    assert all(r['rate']==1 and r['ledger']=='execute' for r in ra+rb)
    assert all(r['entry_progress']==0 for r in a.acceptances+b.acceptances)


def test_sync_waits_charge_time_but_never_consume_the_plan():
    e,actions,rows,obs=run('paper_delay__sync_1x',25)
    assert obs==[0,11,22]
    assert [r['control_step'] for r in rows if r['rate']==0]==[0,1,2,11,12,13,22,23,24]
    assert all(a['entry_progress']==0 for a in e.acceptances)
    np.testing.assert_array_equal(actions[:3,:6],0)
    assert sum(r['rate'] for r in rows)==e.engine.total_consumed==16


def test_async_enters_at_consumed_progress_and_uses_request_observation():
    e,actions,rows,obs=run('paper_delay__pts_k_2x',20)
    assert obs[:3]==[0,7,14]
    assert [a['arrival_step'] for a in e.acceptances[:3]]==[3,10,17]
    assert [a['entry_progress'] for a in e.acceptances[:3]]==[0,6,6]
    assert all(r['ledger']=='async_overlap' for r in rows[7:10])
    assert e.requests[1]['observation_step']==7
    assert e.acceptances[1]['consumed_at_arrival']-e.acceptances[1]['consumed_at_observation']==6


def test_gripper_window_changes_consumed_entry_not_arrival_time():
    e=PaperExecutor(condition('paper_delay__pts_3x'))
    def pred(_):
        raw=prediction(None);raw[:,6]=1
        return raw
    rows=[]
    for tick in range(24):
        _,row,*_=e.step(tick,pred,.03);rows.append(row)
    assert any(r['gripper'] and r['rate']==1 for r in rows)
    assert all(a['arrival_step']-a['observation_step']==2 for a in e.acceptances)
    for a in e.acceptances:
        consumed=sum(r['rate'] for r in rows[a['observation_step']:a['arrival_step']])
        assert a['entry_progress']==consumed


def test_all_conditions_have_matching_decoder_references_and_two_delays():
    rows=paper_conditions();assert len(rows)==22
    for c in rows:
        ref=next(r for r in rows if r['name']==c['matched_reference'])
        assert c['decoder']==ref['decoder'] and c['latency_steps']==ref['latency_steps']
        assert c['input_limit']==4.
