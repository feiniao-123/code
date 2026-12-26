import unittest
from types import SimpleNamespace
from memoryr2_v1.residual_v2 import compact, supplement, compact_frames
from memoryr2_v1.competition import Competition


class ResidualTests(unittest.TestCase):
    def test_compact(self):
        self.assertEqual(compact("Mei: Hi! I did not pay 30. Thanks!"), "Mei: I did not pay 30.")
        self.assertEqual(compact("Mei: Thanks!"), "Mei: Thanks!")

    def test_reward_and_budget(self):
        q=dict(text="Mei: Hi! Bring 17 pens.",dia_id="d2:2",priority=.5,cost=10,session_id=2,session_time="")
        raw=[dict(candidates=[q],cap=10,removed=[],claims=[])]
        frames=compact_frames(raw,lambda s:len(s.split()))
        game=Competition(frames,{"d2:2":-.2})
        self.assertEqual(game.final,("d2:2",))
        self.assertEqual(q["cost"],10)
        self.assertEqual(game.size(game.final),4)
        def read(question, view):
            return dict(context_evidence_ids=["d1:1"]+(["d2:2"] if view.records else []),
                        citation_f1=float(bool(view.records)), answer_f1=0.)
        cfg=dict(residual_v2=True,recovery_weight=.25, future_weight=1., cost_weight=2.,
                 pressure_exponent=2,reward_std_floor=.1,citation_weight=.2,context_weight=.3,cross_weight=.15)
        row=game.reward(SimpleNamespace(records={},sample_id="s",tokens_used=0,budget=10),
                        (0,game.quotes["d2:2"],True),[dict(qa_sign="a",evidence_ids=["d1:1","d2:2"])],cfg,read,1)
        for key,v in dict(citation=.2,context=.15,cross=.15).items():
            self.assertAlmostEqual(row["components"][key],v)

    def test_supplement(self):
        def r(k,t,sid,src):
            return dict(memory_id=str(k),fact_text=t,sources=[dict(session_id=sid,dia_id=src)])
        base=[r(i,"Mei ferry" if i<30 else "taxi",1,i) for i in range(36)]
        extra=[r("x-qd","Mei ferry at noon",1,0),r("b","Mei ferry tickets",2,40)]
        rows=supplement("Which ferry did Mei board?",base+extra)
        self.assertEqual(rows[:30],base[:30])
        self.assertTrue(all(x in rows[:36] for x in extra))
        self.assertEqual(len(set(r["memory_id"] for r in rows)),38)
        self.assertEqual(supplement("Who arrived?",base+extra),base+extra)
