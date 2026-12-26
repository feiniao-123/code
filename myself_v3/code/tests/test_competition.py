import unittest
from types import SimpleNamespace
from memoryr2_v1.competition import Competition,link_candidates

def frame(i, keys, removed=(), claims=()):
    return dict(cap=20, removed=removed, claims=list(claims), candidates=[
        dict(dia_id=k, session_id=i, session_time="", text="Mo: green map", cost=size, priority=.2)
        for k,size in keys])

class TestCompetition(unittest.TestCase):
    def test_joint_cost_and_revaluation(self):
        frames=[frame(1,[("a",10),("b",10)]),frame(2,[("c",20)])]
        scores=dict(a=1.6,b=1.6,c=2.)
        g=Competition(frames,scores)
        self.assertEqual(g.final,("a","b"))
        self.assertEqual(g.events["c"]["competitors"],["a","b"])
        frames[1]["claims"]=["Mo has a green map"]
        frames[1]["candidates"][0]["text"]="Mo: yellow ferry"
        updated=Competition(frames,scores)
        self.assertEqual(updated.final,("c",))
        self.assertEqual(updated.trace[0],g.trace[0])
        self.assertEqual(updated.alternatives("c")[0][1],{"a","b"})

    def test_no_reward_for_retracted_detail(self):
        g=Competition([frame(1,[("a",10)]),frame(2,[],["a"])],dict(a=2.))
        result=g.reward(SimpleNamespace(records={}), (0,g.quotes["a"],True), [],
                        dict(recovery_weight=.25, future_weight=1., cost_weight=2.,
                             pressure_exponent=2,reward_std_floor=.1),None,0)
        self.assertEqual(result["reward_delta"],0)
        self.assertEqual(result["advantages"],[0,0])

    def test_cross_session_and_shared_source(self):
        def record(key,text,sid,src):
            return dict(memory_id=key,fact_text=text,sources=[dict(session_id=sid,dia_id=src)])
        seeds=[record(str(i),"Mo ferry harbor",1,str(i)) for i in range(36)]
        cross=record("x","Mo ferry island",2,"other")
        direct=record("s-qd1-1","board at 8",1,"0")
        pool=seeds+[cross,direct]
        result=link_candidates("Mo ferry",pool,pool,36)
        self.assertEqual(result[:30],seeds[:30])
        self.assertIn(cross,result[:36])
        self.assertIn(direct,result[:36])
        self.assertEqual(len(set(r["memory_id"] for r in result)),len(pool))
