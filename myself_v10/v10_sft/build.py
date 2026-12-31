"""Original English conversations. Deliberately no external corpus or log reader."""
from copy import deepcopy
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"code/src"))
from memoryr2_v1 import v10
from memoryr2_v1.v10 import compact
from memoryr2_v1.prompts import build_extractor_prompt,build_matcher_prompt,build_manager_prompt
from memoryr2_v1.qa_reranker import reranker_prompt
from memoryr2_v1.v10_cycle import match_prompt,manage_prompt,feedback_fact
from memoryr2_v1.retention import Quote
from memoryr2_v1.memory import MemoryBank

# Different casts, venues, project types, crafts and phrasings for each partition.
SETS=[
("train",128,"Aven Rilka Tamlin Fesia Zoran Elrik Mivar Ketra Dalan Veska Nilo Maelin Tarin Juno Calen Seren",
"Brineford Ashquay Thornbay Haleport Reedvale Moorgate Fernwich Quillhaven",
"lantern parade|glass show|kite festival|puppet workshop|choir recital|print fair|pottery sale|poetry night",
"clay whistles|paper cranes|linen banners|wooden frames|wool scarves|reed baskets|painted tiles|wax seals"),
("validation",16,"Oriel Belin Yara Norvi Caspar Isen Selke Varin","Frostmill Wrenhill Oatbridge Pinecut",
"weaving class|dance showcase|seed exchange|chess tournament","felt hats|brass pins|silk ribbons|reed mats"),
("test",16,"Tova Brennis Yarin Moki Nera Ivor Doria Sylvi","Mapledock Rushbank Elmglen Mistcove",
"jazz brunch|orchid exhibition|book auction|mask contest","oak stools|stone pendants|canvas bags|leather belts")]
DAYS="Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def make(spec,idx):
    split,count,names,places,events,objects=spec
    rows=[]
    worlds=[]
    rng=random.Random(10061+idx)
    v10.enabled.set(True)
    for n in range(count):
        wid=f"atelier-{idx}-{n}"
        a,b,c,d=rng.sample(names.split(),4)
        p,t,z,u=rng.sample(places.split(),4)
        event,other,third=rng.sample(events.split("|"),3)
        thing,extra,craft=rng.sample(objects.split("|"),3)
        day,later,last=rng.sample(DAYS,3)
        num,m,h=rng.sample(range(3,89),3)
        color,tint=rng.sample("amber green violet blue scarlet silver orange".split(),2)
        year=rng.randint(2032,2045)
        start=rng.randint(1,20)
        chunks=[]
        questions=[]
        fullfacts=[]
        def add(role,task,prompt,target):
            raw=compact(target) if not isinstance(target,str) else target
            if isinstance(prompt,v10.LocalPrompt):
                decoded=json.loads(prompt.resolve(raw))
                if task=="write":
                    _,incoming,candidates,_,_=prompt.args
                    bank=MemoryBank(wid,5,None,len,12000)
                    bank.records=deepcopy({r["memory_id"]:r for r in candidates})
                    bank.tokens_used=sum(len(r["fact_text"]) for r in candidates)
                    event_out=bank.apply(decoded,incoming,set(bank.records),1,"check")
                    if event_out["error"] or event_out["operation"]!=decoded["operation"]:
                        raise ValueError(event_out)
            if task=="read":
                pool=json.loads(prompt.split("Candidates:\n")[-1])
                if not 0<len(pool)<=30 or not all(1<=i<=len(pool) for i in target["selected_memory_ids"]):
                    raise ValueError("Invalid QA target")
            rows.append(dict(world=wid,role=role,task=task,prompt=str(prompt),target=raw))
        def utter(who,s,*claims):
            return who,s,claims
        def chat(who,*opts):
            return utter(who,rng.choice(opts))
        def F(who,pred,obj):
            return (who,pred,obj)
        def fact(claim,key):
            who,pred,obj=claim
            return dict(dia_id=key,fact_text=f"{who} {pred} {obj}.",fact=dict(subject=who,predicate=pred,
                        object=obj,attributive=0,adverbial=0,complement=0))
        def session(groups):
            rng.shuffle(groups)
            sid=start+len(chunks)
            turns=[]
            facts=[]
            for group in groups:
                for who,s,claims in group:
                    key=f"d{sid}:{len(turns)+1}"
                    turns.append(dict(speaker=who,text=s,dia_id=key))
                    facts.extend(fact(x,key) for x in claims)
                if rng.random()<.5:
                    turns.append(dict(speaker=rng.choice([a,b]),text=rng.choice(["Right, go on.","Give me a second.",
                          "That makes sense.","Hang on, I missed the last bit.","What else?","Fair enough."]),
                                      dia_id=f"d{sid}:{len(turns)+1}"))
            chunk=dict(session_id=sid,chunk_sign=sid,turns=turns,session_time=f"{year}-03-{3+len(chunks)*6:02}")
            add("extractor","extract",build_extractor_prompt(wid,chunk,chunks[-1]["turns"][-4:] if chunks else None),dict(facts=facts))
            chunks.append(chunk)
            fullfacts.extend(dict(f,session_time=chunk["session_time"],session_id=sid) for f in facts)
        plan=F(a,"booked",f"the {event} at {p} for {day}")
        move=F(a,"rescheduled",f"the {event} at {p} from {day} to {later}")
        partner=F(c,"is helping",f"{a} with the {event}")
        made=F(b,"made",f"{num} {thing} in {t}")
        origin=F(b,"learned to make",f"{thing} from {d}")
        refusal=F(a,"did not hire",f"a photographer for the {event}")
        second=F(b,"booked",f"the {other} at {u} for {last}")
        room=F(a,"chose",f"the {color} room at {p}")
        lost=F(b,"lost",f"{m} {extra} in {z}")
        sponsor=F(d,"paid for",f"the {other} at {u}")
        stock=F(a,"packed",f"{h} {craft} for the {event}")
        route=F(b,"travels to",f"{t} by ferry")
        alt=F(b,"prefers",f"{tint} to {color}")
        # Exchanges can move as units. Answers to follow-up questions retain the original speaker.
        session([
          [chat(b,"Did you get through to the venue?","Any luck with the booking?",f"How is the {event} coming along?"),
           utter(a,[f"At last! I booked the {event} at {p} for {day}.",
                    f"They called back. The {event} is booked for {day} at {p}, under my name.",
                    f"I got {p} for the {event}. I booked it for {day}."][idx],plan),
           chat(b,"Doing all of that alone?","Who's on your team?"),
           utter(a,f"{c} is helping me with it.",partner)],
          [chat(a,f"How many {thing} did you finish?","What came out of the studio this week?"),
           utter(b,rng.choice([f"I made {num} {thing} in {t}.",f"Guess what? I made {num} {thing} in {t}.",
                               f"Over in {t} I made {num} {thing} in the end."]),made),
           chat(a,"Who taught you?","Where did you learn how to do that?"),
           utter(b,f"{d} showed me how to make them.",origin)],
          [chat(b,f"Any pictures planned for the {event}?","What about someone with a camera?"),
           utter(a,f"I didn't hire a photographer for the {event}.",refusal),
           chat(b,"Should I ask around?","Would you like a recommendation?"),chat(a,"Let's leave it for now.","I'll think about it.")],
          [chat(a,"And your booking?","You had a date to settle too, right?"),
           utter(b,f"I booked the {other} at {u} for {last}.",second),
           chat(a,"That sounds promising.","Hope it goes well.")]])
        session([
          [chat(b,f"Is {day} still good for the {event}?",f"I wrote down {day} for your {event}. Is that right?"),
           utter(a,[f"No, I rescheduled the {event} at {p} from {day} to {later}.",
                    f"We had to change it. I moved the {event} at {p} to {later} instead of {day}.",
                    f"Strike out {day}. I switched the {event} at {p} to {later}."][idx],move),
           chat(b,"Which room did you end up with?","Any word on the room?"),
           utter(a,f"I chose the {color} room at {p}.",room)],
          [chat(a,f"Did you find those {extra}?","Why the long face?"),
           utter(b,f"I lost {m} {extra} in {z}.",lost),chat(a,"Oh dear. Can I help?","What a pain. Any leads?"),
           chat(b,"No idea yet.","Let's talk about it later.")],
          [chat(b,f"Who's bringing supplies to the {event}?","Are you ready for the setup?"),
           utter(a,f"I packed {h} {craft} for the {event}.",stock),chat(b,"That should help.","Good thinking.")],
          [chat(a,f"How did you cover the cost of the {other}?","Is your venue sorted?"),
           utter(b,f"{d} paid for the {other} at {u}.",sponsor),chat(a,"That's generous.","What a relief.")],
          [chat(a,f"How do you normally get to {t}?","Are you still going across the water?"),
           utter(b,f"I take the ferry to {t}.",route),chat(a,"Even when it rains?","Is that a long ride?"),
           chat(b,"Depends on the day.","Sometimes.")]])
        recovered=F(b,"recovered",f"the {m} missing {extra} in {z}")
        withdrew=F(b,"withdrew",f"the claim that {d} paid for the {other} at {u}")
        session([
          [chat(a,f"Remember the {extra} you lost in {z}?","Did someone call you back about the missing items?"),
           utter(b,f"Yes! I recovered the {m} missing {extra} in {z}.",recovered),
           chat(a,"All of them?","Really?"),chat(b,"Every single one.","Yes, finally.")],
          [chat(a,f"Should I thank {d} for paying?","Can I send a thank-you card?"),
           utter(b,f"Wait, I was wrong about {d} paying for the {other} at {u}. Please take that back.",withdrew),
           chat(a,"Do you know who did?","Any idea who to thank instead?"),chat(b,"I'm still checking.","No idea.")],
          [chat(a,f"{tint.capitalize()} or {color}?","Which of those colors works for you?"),
           utter(b,f"I prefer {tint} to {color}.",alt),chat(a,"I'll keep that in mind.","Interesting choice.")],
          [chat(b,f"Could you remind me which room you chose at {p}?","What did you decide about the room?"),
           utter(a,f"The {color} room at {p}.",room),chat(b,"Thanks, that's what I thought.","Right, of course.")],
          [chat(a,f"Was the ferry to {t} busy?","Do you have time for a call?"),chat(b,"Can we talk tomorrow?","Ask me later."),
           chat(a,"Sure, no rush.","Of course.")]])
        # A slower, less structured conversation, with an interruption, a correction,
        # a non-event and two independent details in one utterance.
        hobby,skill=rng.sample(["sketching","rowing","baking","stargazing","cycling","gardening"],2)
        pet=rng.choice(["clock","telescope","accordion","loom","camera","map"])
        season=rng.choice(["autumn","winter","spring","summer"])
        milestone=F(b,"started",f"{hobby} with {c} last {season}")
        price=F(a,"paid",f"{m} credits for a {pet} in {z}")
        gift=F(a,"gave",f"the {pet} to {d}")
        refusal2=F(b,"declined",f"a {skill} course in {u}")
        travel=F(a,"spent",f"{h} days in {z}")
        blocks=[
            [chat(a,f"How long have you been {hobby}?","Any new routines lately?"),
             utter(b,rng.choice([f"Last {season} I started {hobby} with {c}.",
                  f"I started {hobby} with {c} last {season}."]),milestone),
             chat(a,"Would you recommend it?","Would I be any good at it?"),
             chat(b,"Only one way to find out!","Why don't you come along?")],
            [chat(b,f"You mentioned the market in {z}. Find anything?","What was in that parcel?"),
             utter(a,f"I paid {m} credits for a {pet} in {z}. I gave it to {d}.",price,gift),
             chat(b,"What a present!","Was it hard to wrap?"),
             chat(a,"You can imagine.","Quite a story there.")],
            [chat(a,f"How about that {skill} course in {u}?","Did you sign up for the other course?"),
             utter(b,f"I declined the {skill} course in {u}.",refusal2),
             chat(a,"Too soon?","Not enough time?"),chat(b,"Hard to say.","Let's change the subject.")],
            [chat(b,f"How long were you away in {z}?",f"You were in {z} for {num} days, right?"),
             utter(a,f"Actually I spent {h} days in {z}, not {num}.",travel),
             chat(b,"Oh, my mistake.","I always mix that up.")]]
        if n%3:
            blocks.append([chat(a,"Before I forget, what was that about the weekend?","Are we still on for tomorrow?"),
                           chat(b,"Nothing definite yet.","Can I get back to you?")])
        session(blocks)
        def find(cl):
            return next(x for x in fullfacts if x["fact_text"]==" ".join(cl)+".")
        def rec(cl):
            f=find(cl)
            return dict(memory_id=wid+"-"+f["dia_id"],fact_text=f["fact_text"],fact=f["fact"],
                        sources=[dict(dia_id=f["dia_id"],session_time=f["session_time"],session_id=f["session_id"])])
        incoming=dict(find(move),fact_id="internal-only")
        unsure=dict(incoming,fact_text=f"{a} might move the {event} again, but is not sure.")
        pools=[second,made,lost,route,alt,stock,refusal,partner]
        for size in [0,1,2,4]:
            for op,new,old in [('ADD',incoming,None),('NOOP',unsure,None),
                               ('UPDATE',incoming,plan),('DELETE',find(withdrew),sponsor),
                               ('UPDATE',fullfacts[-1] if fullfacts[-1]['fact_text']==find(room)['fact_text'] else
                                [f for f in fullfacts if f['fact_text']==find(room)['fact_text']][-1],room)]:
                if not size and old:continue
                pool=[rec(x) for x in rng.sample(pools,size-int(bool(old)))]
                if old:pool.append(rec(old))
                rng.shuffle(pool)
                index=pool.index(rec(old))+1 if old else None
                f=feedback_fact(new,[rec(rng.choice(pools))["fact_text"]] if rng.random()<.5 else [])
                mp=build_matcher_prompt(f,pool,5)
                sel=compact(dict(selected_memory_ids=[index] if index else []))
                mp.resolve(sel)
                add("matcher","match",mp,sel)
                gp=build_manager_prompt(f,pool,12000,rng.randrange(150,9000))
                target=compact(dict(operation=op,target=index,retain=old==room))
                add("manager","write",gp,target)
        # Same visible pool, different outcomes. The model must check the incoming claim.
        for cl in [made,stock,price,travel]:
            f=find(cl)
            old=rec(cl)
            oldnum=num if cl==made else m if cl==price else h
            old["fact_text"]=old["fact_text"].replace(str(oldnum),str(oldnum+1))
            old["sources"]=[dict(dia_id="d90:1",session_time=str(year-1))]
            pool=[old]+[rec(x) for x in rng.sample([plan,route,second,alt],rng.choice([0,1,2,3]))]
            rng.shuffle(pool)
            at=pool.index(old)+1
            used=rng.randrange(50,7000)
            for op,body in [("ADD",f["fact_text"].replace(cl[0],d,1)),("UPDATE",f["fact_text"]),
                            ("DELETE",cl[0]+" withdrew the report that "+old["fact_text"]),
                            ("NOOP",cl[0]+" is unsure and cannot confirm this estimate: "+f["fact_text"])]:
                add("manager","write",build_manager_prompt(dict(f,fact_text=body),pool,12000,used),
                    dict(operation=op,target=at if op in ("UPDATE","DELETE") else None,retain=False))
        # Matched counterexamples: identical incoming text can be a new purchase,
        # repeat, or correction. Candidate count and operation vary independently.
        for cl in (price,milestone,travel):
            f=find(cl)
            for same in (False,True):
                available=[rec(rng.choice([move,origin,refusal2])),rec(cl if same else gift)]
                rng.shuffle(available)
                pos=available.index(rec(cl))+1 if same else None
                add("matcher","match",build_matcher_prompt(f,available,5),dict(selected_memory_ids=[pos] if same else []))
                add("manager","write",build_manager_prompt(f,available,12000,800),
                    dict(operation="NOOP" if same else "ADD",target=None,retain=False))
        if n%4==0:
            quiet=[dict(dia_id=f"d80:{i+1}",speaker=x,text=q) for i,(x,q) in enumerate([
                (a,"Can you hear me?"),(b,"Only just."),(a,"Better now?"),(b,"Much better."),
                (a,"Were you going to say something?"),(b,"It can wait."),(a,"All right."),(b,"Talk later?")])]
            add("extractor","extract",build_extractor_prompt(wid,dict(session_id=80,turns=quiet)),dict(facts=[]))
        # Multiple independent records can support a single correction.
        for cl in [plan,made]:
            old=rec(cl)
            piece=dict(old,memory_id="supplement",fact_text=old["fact_text"].replace(str(num)+" ","").replace(" for "+day,""))
            pool=[old,piece,rec(second),rec(alt)]
            rng.shuffle(pool)
            add("matcher","match",build_matcher_prompt(find(cl),pool,5),
                dict(selected_memory_ids=sorted([pool.index(old)+1,pool.index(piece)+1])))
        # Same old quote, identical hint and budget, but changing one claim changes the decision.
        for cl,short,wrong in [(made,f"{b} made {thing} in {t}.",f"{a} made {num} {thing} in {t}."),
                               (plan,f"{a} booked the {event} at {p}.",f"{c} booked the {event} at {p} for {day}."),
                               (stock,f"{a} packed {craft} for the {event}.",rec(second)["fact_text"])]:
            f=find(cl)
            body="I "+cl[1]+" "+cl[2]+"."
            text=cl[0]+": "+rng.choice(["","Guess what? ","Well, "])+body
            q=Quote(f["dia_id"],text,f["session_id"],f["session_time"],len(body.split())+5,1)
            if not v10.supported(q,f["fact_text"]):raise ValueError(text)
            add("extractor","absorb",v10.absorb_prompt(q),dict(facts=[{k:f[k] for k in ("dia_id","fact","fact_text")}]))
            hint=rng.randrange(6)
            for truth,rel,take,review in [(f["fact_text"],0,0,0),(short,1,1,2),(wrong,4,1,1)]:
                claims=[truth,rec(alt)["fact_text"]]
                add("matcher","relation",match_prompt(text,claims),str(rel))
                for old,label in [(False,take),(True,review)]:
                    add("manager","review" if old else "admission",manage_prompt(text,claims,hint,old,q.cost,90,[]),str(label))
            for victim in [rec(lost)["fact_text"],rec(origin)["fact_text"]]:
                # Same possible victim, useful if missing, dispensable if already covered.
                for covered in [True,False]:
                    claims=[short, victim if covered else wrong]
                    add("manager","admission",manage_prompt(text,claims,hint,False,q.cost,0,[victim]),str(int(covered)))
        for text,truth,rel,label in [
            (f"{a}: I booked the {event} at {z}.",rec(plan)["fact_text"],2,1),
            (f"{a}: I moved the {event} from {day} to {later}.",rec(plan)["fact_text"],3,1),
            (f"{b}: I met {d} through {a} at the {event}.",rec(partner)["fact_text"],5,1),
            (f"{b}: Did you book the {event}?",rec(plan)["fact_text"],0,0)]:
            add("matcher","relation",match_prompt(text,[truth]),str(rel))
            add("manager","admission",manage_prompt(text,[truth],rng.randrange(6),False,17,60,[]),str(label))
        for ask,ans,positive in [
          (f"Who received the {pet} from {a}?",d,[gift]),
          (f"How many days did {a} spend in {z}?",str(h),[travel]),
          (f"Which activity did {b} take up with {c}?",hobby,[milestone]),
          (f"Where did {b} make the {thing}?",t,[made]),(f"How many {thing} did {b} make?",str(num),[made]),
          (f"Who taught {b} to make {thing}?",d,[origin]),(f"How does {b} get to {t}?","ferry",[route]),
          (f"Which day was the {event} moved to?",later,[move]),(f"Who is helping {a} with the {event}?",c,[partner]),
          (f"Which room did {a} choose?",color,[room]),(f"How many {craft} did {a} pack?",str(h),[stock]),
          (f"Which color does {b} prefer?",tint,[alt]),(f"How many {extra} did {b} recover?",str(m),[recovered]),
          (f"Which day was the {event} first booked for and what day is it now?",day+" "+later,[plan,move]),
          (f"Who taught {b} the craft and how does {b} travel to {t}?",d+" ferry",[origin,route])]:
            src=[find(cl)["dia_id"] for cl in positive]
            questions.append(dict(question=ask,answer=ans,qa_sign=len(questions)+1,evidence_ids=src,category=2 if len(src)>1 else 1,
                             has_complete_evidence=True,evidence_sessions=[find(cl)["session_id"] for cl in positive],
                             last_evidence_chunk=max(find(cl)["session_id"] for cl in positive)))
            pool=[rec(cl) for cl in [made,origin,route,move,partner,room,stock,alt,recovered,second,refusal,price,gift,travel,milestone,refusal2]]
            if plan in positive:pool.append(rec(plan))
            if n%2 and made in positive:
                pool[0]["fact_text"]=f"{b}: I made {num} {thing} in {t}."
            fillers=[dict(memory_id="foil-"+str(i),fact_text=txt,
                          sources=[dict(dia_id="d90:"+str(i+1),session_time=chunks[i%4]["session_time"])])
                     for i,txt in enumerate([f"{c} took the bus to {z}.",f"{d} prefers {color} to {tint}.",
                     f"{c} spent {num} days in {u}.",f"{d} made {h} {thing} in {u}.",
                     f"{c} chose the {tint} room at {z}.",f"{d} packed {m} {craft} for the {third}.",
                     f"{c} learned {skill} from {b}.",f"{a} helped {c} at the {third}.",
                     f"{b} visited {z} on {last}.",f"{c} gave a lamp to {d}.",
                     f"{b} prefers to work on {later}.",f"{d} sent a letter to {a}.",
                     f"{c} brought {m} {thing} to {p}.",f"{d} teaches {skill} in {p}."])]
            pool.extend(rng.sample(fillers,rng.randrange(0,min(len(fillers),30-len(pool))+1)))
            positives=[next(x for x in pool if x["memory_id"]==rec(cl)["memory_id"] and (cl!=gift or x["fact_text"]==find(cl)["fact_text"])) for cl in positive]
            rng.shuffle(pool)
            for order in [pool,pool[::-1]]:
                add("qa_reranker","read",reranker_prompt(ask,order,10),dict(selected_memory_ids=[
                    next(i for i,row in enumerate(order,1) if row is target) for target in positives]))
            if len(src)==1 and rng.random()<.45:
                negatives=[x for x in pool if x["sources"][0]["dia_id"] not in src]
                add("qa_reranker","read",reranker_prompt(ask,negatives,10),dict(selected_memory_ids=[]))
        worlds.append(dict(sample_id=wid,chunks=chunks,questions=questions,questions_by_last_chunk={},gold=fullfacts))
    return rows,worlds


def build(check):
    old=v10.enabled.set(True)
    manifest={"splits":{},"origin":"original studio conversations, seed 10061, no corpus inputs"}
    seen=set()
    def emit(name,b):
        if check:
            if (HERE/name).read_bytes()!=b:raise ValueError("Dataset mismatch "+name)
        else:(HERE/name).write_bytes(b)
        return hashlib.sha256(b).hexdigest()
    for idx,spec in enumerate(SETS):
        split=spec[0]
        rows,worlds=make(spec,idx)
        unique={}
        for r in rows:
            if unique.setdefault(r["prompt"],r)["target"]!=r["target"]:raise ValueError("Label conflict "+str(r))
        if seen.intersection(unique):raise ValueError("Split overlap")
        seen.update(unique)
        rows=list(unique.values())
        def blob(items):return "".join(compact(x)+"\n" for x in items).encode()
        manifest["splits"][split]=dict(rows=len(rows),worlds=len(worlds),roles=dict(Counter(x["role"] for x in rows)),
            tasks=dict(Counter(x["task"] for x in rows)),sha256=emit(split+".jsonl",blob(rows)),
            world_sha256=emit(split+"_worlds.jsonl",blob(worlds)))
    emit("manifest.json",(json.dumps(manifest,indent=2)+"\n").encode())
    v10.enabled.reset(old)
    print("[preflight] V10 independent data",[(k,v["rows"]) for k,v in manifest["splits"].items()])

if __name__=="__main__":
    build("--check" in sys.argv)
