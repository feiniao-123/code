"""Standalone synthetic four-way contrasts. Never imports benchmark data or training logs."""
import sys,json,random,hashlib,re
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'code/src'))
from memoryr2_v1.duo import match_prompt,compare_prompt

NAMES="""Brena Kesio Mavo Nelka Thilo Suvi Emino Faris Omi Zaira Lurik Aylen Sibel Kessa Elron Minka
Pelin Aroki Fenna Talio Ondra Jessa Renzo Avira Maeli Telyn Garin Nevio Orsa Bexi Yolan Vaska
Cerin Iona Ulric Della Nelis Inara Moren Sivan Jory Neris Kaela Breno Zevi Arlen Meris Calix
Saela Beric Corin Venna Alix Nori Indra Elio Lyra Taren Evin Darya Roxen Una Ivoa Jorin
Sylvi Halden Navin Kelda Nilo Toren Odel Rhea Leni Vela Maren Senna Iver Dalo Fina Edda
Meira Talin Senko Ilya Esra Leif Adae Kiran Eira Lio Faron Novi Ruta Aster Olin Runa""".split()
EVENTS="""ceramics market|planetarium tour|lantern walk|textile fair|puppet show|cider tasting|cello recital|clock exhibit|quilt sale|kite festival|orchard survey|poetry reading|loom workshop|seed exchange|tide survey|print auction|viola rehearsal|museum picnic|fossil display|robotics demo|reed concert|origami class|chess clinic|ice carving show""".split('|')
SPLITS={'train':(0,64),'validation':(64,80),'test':(80,96)}


def scenes(split):
    lo,hi=SPLITS[split]
    mode=list(SPLITS).index(split)
    for n in range(lo,hi):
        rng=random.Random(78172+n)
        a=NAMES[n]
        b=NAMES[lo+(n-lo+1)%(hi-lo)]
        e=EVENTS[n//4]
        month=['March','June','August','November'][n%4]
        date=f"{month} {rng.randrange(4,21)}"
        hall=f"{rng.choice(['Sable','Amber','Cedar','Elm','Pearl'])} Hall {n+10}"
        x,y=rng.randrange(11,44),rng.randrange(51,90)
        # Each item is a true detail and a paraphrase that independently supports it.
        facts=[
          (f"{a}: I printed {x} tickets for the {e}.",f"{a} printed {x} tickets for the {e}."),
          (f"{a}: We booked {hall} for the {e}.",f"The venue booked for the {e} was {hall}."),
          (f"{a}: The {e} opens on {date}.",f"Opening day for the {e} is {date}."),
          (f"{b}: I printed {y} tickets for the {e}.",f"{b} printed {y} tickets for the {e}."),
          (f"{a}: I didn't hire a van for the {e}.",f"{a} did not rent a van for the {e}."),
          (f"{a}: I moved the {e} indoors because of hail.",f"Hail prompted {a} to move the {e} inside."),
          (f"{b}: I can help at the {e} only if my shift ends early.",f"{b} needs an early end to the shift to help at the {e}."),
          (f"{a}: I withdrew my offer to handle food at the {e}.",f"{a} rescinded the offer to arrange food at the {e}."),
          (f"{b}: I paid {x} dollars for the {e} signs.",f"The {e} signs cost {b} ${x}."),
          (f"{a}: I paid {x} dollars for the {e} lights.",f"{a} spent ${x} on lighting for the {e}."),
          (f"{b}: We changed the {e} doors time from 8 to 9 in the morning.",f"Doors for the {e} moved from 8 am to 9 am."),
          (f"{b}: I never promised to deliver chairs for the {e}.",f"{b} made no promise about chair delivery for the {e}."),
        ]
        if mode:
            # Entire scene, participants, event and these ways of expressing it are held out.
            facts[0]=(f"{a}: My ticket print run for the {e} came to {x}.",f"For the {e}, {x} tickets were printed by {a}.")
            facts[3]=(f"{b}: My ticket print run for the {e} came to {y}.",f"For the {e}, {y} tickets were printed by {b}.")
            facts[4]=(f"{a}: Rent a van for the {e}? I didn't.",f"No van was rented by {a} for the {e}.")
            facts[5]=(f"{a}: Hail! That's why I took the {e} inside.",f"{a} relocated the {e} indoors due to hail.")
            facts[1]=(f"{a}: Guess where we booked the {e}? {hall}!",f"The {e} reservation is at {hall}.")
        if mode==2:
            facts[2]=(f"{a}: Mark {date} for the opening of the {e}.",f"The {e} begins on {date}.")
            facts[10]=(f"{b}: The {e} now opens at nine, an hour later than eight in the morning.",f"The {e} opening shifted from 8 to 9 am.")
        for j,(u,v) in enumerate([(0,3),(1,2),(4,11),(5,6),(7,10),(8,9),(0,8),(3,9),(2,5),(6,7),(1,4),(10,11)]):
            rest=[i for i in range(len(facts)) if i not in (u,v)]
            rng.shuffle(rest)
            common=[facts[t][1] for t in rest[:3]]
            if j==5:
                # Both quantities and both people already occur in the background.
                common.append(f"{a} and {b} compared signs and lights costing ${x} each at the {e}.")
            options=[[facts[t][0]] for t in (u,v)]
            # Additional supported detail in a quote or incumbent bundle.
            if j%3==1:
                options[n%2].append(facts[rest[0]][0])
            if j%3==2 and j<6:
                for side in (0,1):
                    speaker,body=options[side][0].split(': ',1)
                    other=next(facts[t][0] for t in rest if facts[t][0].startswith(speaker+': '))
                    if other.split(': ',1)[0]==speaker:
                        idx=next(t for t in rest if facts[t][0]==other)
                        if facts[idx][1] not in common:
                            common.append(facts[idx][1])
                        options[side][0]=speaker+': '+other.split(': ',1)[1]+' '+body
            # Six original contrasts plus six role-binding contrasts with matched vocabulary.
            # In a role-binding contrast both activities can be true of each person.
            if j>=6:
                c=NAMES[lo+(n-lo+2)%(hi-lo)]
                tasks=[
                    ("checked","passes","badges"),("designed","posters","flyers"),
                    ("reserved","tables","benches"),("counted","tickets","seats"),
                    ("repaired","clocks","lamps"),("inspected","gates","stairs")]
                verb,obj,other=tasks[j-6]
                if mode==1:
                    verb,obj,other=[("sorted","folders","cards"),("drew","maps","plans"),
                        ("packed","cups","plates"),("weighed","boxes","bags"),
                        ("cleaned","mirrors","windows"),("tested","speakers","microphones")][j-6]
                if mode==2:
                    verb,obj,other=[("moved","ladders","chairs"),("painted","doors","rails"),
                        ("ordered","caps","shirts"),("labelled","cables","plugs"),
                        ("measured","panels","boards"),("delivered","flags","banners")][j-6]
                # Same words in each core, different bindings. Costs, names and positions
                # cannot individually reveal which quote is redundant.
                options=[[f"{person}: I {verb} the {obj} for the {e}."] for person in (a,b)]
                if j%2:
                    options=[[f"{c}: {person} {verb} the {obj} for the {e}."] for person in (a,b)]
                common=[f"{c} took notes at the {e}.",f"The {e} team met on {date}."]
                if j==6:
                    options=[[f"{person}: I checked {x} passes at the {e}."] for person in (a,b)]
                if j==7:
                    options=[[f"{c}: {person} did not design the posters for the {e}."] for person in (a,b)]
                if j%3==1:
                    options[n%2].append(f"{c}: I took notes at the {e}.")
            # Discourse markers vary by scene, independently of the two opposite labels.
            for option in options:
                if (n+j)%3==0:
                    who,body=option[0].split(": ",1)
                    option[0]=who+": "+rng.choice(["I almost forgot. ","Hey! ","By the way, "])+body
                if (n+j)%5==0:
                    option[0]+=" How about you?"
            for world,t in enumerate((u,v)):
                if j<6:
                    core=[*common,facts[t][1]]
                else:
                    first,second=(a,b) if world==0 else (b,a)
                    if mode==0:
                        bound=[f"{first} {verb} the {obj} for the {e}.",f"{second} {verb} the {other} for the {e}."]
                    elif mode==1:
                        bound=[f"For the {e}, the {obj} were {verb} by {first}.",f"For the {e}, the {other} were {verb} by {second}."]
                    else:
                        bound=[f"At the {e}, {first} {verb} the {obj} and {second} {verb} the {other}."]
                    if j==6:
                        bound=[f"The {e} log lists {first} as checking {x} passes.",
                               f"{second} checked {y} tickets at the {e}."]
                    if j==7:
                        bound=[f"{first} did not design the posters for the {e}.",
                               f"{second} did not design the flyers for the {e}."]
                    core=[*common,*bound]
                rng.shuffle(core)
                for side in (0,1):
                    y=int(side!=world)
                    left,right=options[1-side],options[side]
                    for role in ['matcher','manager']:
                        if role=='matcher':
                            # Compare a single utterance. Bundle extras are already in the core.
                            prompt=match_prompt(core,right[0])
                            visible=right[0]
                        else:
                            prompt=compare_prompt(core,left,right)
                            visible=[left,right]
                        yield role,dict(scene=n,group=f"{n}-{j}",pair_id=f"{n}-{j}-{side}",world=world,
                                        side=side,label=y,core=core,options=visible,prompt=prompt)


def build(check):
    seen=set()
    report={}
    for role in ['matcher','manager']:
        folder=ROOT/role
        if not check:
            folder.mkdir(exist_ok=True)
        audit=[]
        def output(name,rows):
            p=folder/(name+'.jsonl')
            data=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows).encode()
            if check:
                if p.read_bytes()!=data:
                    raise ValueError(f"Changed data: {p}")
            else:
                p.write_bytes(data)
        participants=set()
        for split in SPLITS:
            lo,hi=SPLITS[split]
            ids=set(NAMES[lo:hi])|set(EVENTS[lo//4:hi//4])
            if ids.intersection(participants) or len(ids)!=hi-lo+(hi-lo)//4:
                raise ValueError("Participant or event overlap")
            participants.update(ids)
            rows=[x for r,x in scenes(split) if r==role]
            random.Random(20261226).shuffle(rows)
            data=[]
            groups=defaultdict(list)
            for line,x in enumerate(rows,1):
                p=x['prompt']
                if p in seen:
                    raise ValueError("duplicate "+x['group'])
                seen.add(p)
                groups[x['group']].append(x)
                data.append(dict(messages=[dict(role='user',content=p),dict(role='assistant',content=str(x['label']))]))
                audit.append(dict(split=split,line=line,prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                                  **{k:x[k] for k in ('scene','group','pair_id','world','side','label')}))
            if len(rows)%8 or any(len(g)!=4 for g in groups.values()):
                raise ValueError("Invalid group sizes")
            stats={}
            for key in ('core','options'):
                buckets=defaultdict(Counter)
                for x in rows:
                    buckets[json.dumps(x[key])][x['label']]+=1
                if any(z[0]!=z[1] for z in buckets.values()):
                    raise ValueError(f"Shortcut: {key}")
                stats[key+'_only_ceiling']=sum(max(z.values()) for z in buckets.values())/len(rows)
            # A token-overlap baseline, untrained on validation or test.
            def words(s):
                return set(re.findall("[a-z0-9]+",s.lower()))
            def overlap(x):
                core=words(" ".join(x['core']))
                def missing(text):
                    t=words(text)
                    return len(t-core)/len(t)
                if role=="matcher":
                    return missing(x['options'])
                a,b=[missing(" ".join(side)) for side in x['options']]
                return b-a
            samples=[(overlap(x),x['label']) for x in rows]
            def accuracy(t):
                return sum(.5 if value==t else int((value>t)==label) for value,label in samples)/len(samples)
            if split=="train":
                threshold=max([i/100 for i in range(101)],key=accuracy) if role=="matcher" else 0
            stats.update(overlap_threshold=threshold,overlap_accuracy=round(accuracy(threshold),5))
            report[role+'_'+split]=dict(rows=len(rows),groups=len(groups),**stats)
            output(split,data)
        output('audit',audit)
    print(json.dumps(report,indent=2))
    p=ROOT/'audit_summary.json'
    payload=json.dumps(report,indent=2)+'\n'
    if check:
        if p.read_text(encoding='utf8')!=payload:
            raise ValueError("Audit report mismatch")
    else:
        p.write_bytes(payload.encode())

if __name__=='__main__':
    build('--check' in sys.argv)
