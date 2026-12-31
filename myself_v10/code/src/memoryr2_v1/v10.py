"""Local indices are valid for exactly one prompt, including replay branches."""
from contextvars import ContextVar
import json
import re
from .json_utils import parse_json_object
from .fidelity import NEGATION, NUMBER_PATTERN

enabled=ContextVar("v10_local_ids",default=False)

def compact(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"))


class LocalPrompt(str):
    def __new__(cls,role,fact,pool,limit,used=0,force=None):
        info={k:fact[k] for k in ("fact_text","session_time","prior_evidence") if fact.get(k)}
        choices=[dict(index=i,text=r["fact_text"],times=list(dict.fromkeys(
            s.get("session_time","") for s in r["sources"]))) for i,r in enumerate(pool,1)]
        if role=="matcher":
            task=('Choose only the same event or claim, including explicit corrections or withdrawals. '
                  'A shared topic or person alone is insufficient. Return only {"selected_memory_ids":[1]} '
                  'using distinct 1-based positions, or an empty list if none.')
        else:
            task=('Manage one fact. ADD a new event, NOOP uncertain chatter, UPDATE the same event, '
                  'DELETE only an explicit withdrawal. For UPDATE retain the old statement only when '
                  'still true and useful. Never import details from prior evidence into the new claim. '
                  'Return only {"operation":"UPDATE","target":1,"retain":false}. '
                  'Target is a 1-based candidate position for UPDATE/DELETE, null otherwise. '
                  'Use retain=true only for UPDATE. At capacity ADD may specify evict as an obsolete position. '
                  f'Used {used} of {limit} tokens.')
        text=task+"\nIncoming: "+compact(info)+"\nCandidates: "+compact(choices)
        if force:
            text+="\nFor this counterfactual choose "+force+(" with target 1." if force in ("UPDATE","DELETE") else ".")
        obj=super().__new__(cls,text)
        obj.args=role,fact,pool,limit,used
        return obj

    def forced(self,operation):
        return LocalPrompt(*self.args,force=operation)

    def resolve(self,raw):
        role,fact,pool,limit,_=self.args
        def at(i):
            if type(i)!=int or not 1<=i<=len(pool):
                raise ValueError("invalid candidate position")
            return pool[i-1]
        obj=parse_json_object(raw)
        if obj is None:
            raise ValueError("bad JSON")
        if role=="matcher":
            ids=obj.get("selected_memory_ids")
            if not isinstance(ids,list) or len(ids)>limit:
                raise ValueError("invalid list")
            keys=[at(i)["memory_id"] for i in ids]
            if len(set(keys))!=len(keys):
                raise ValueError("duplicate position")
            return compact(dict(selected_memory_ids=keys))
        op=obj.get("operation")
        keep=obj.get("retain",False)
        if op not in ("ADD","UPDATE","DELETE","NOOP") or type(keep)!=bool or (keep and op!="UPDATE"):
            raise ValueError("invalid operation")
        if set(obj)-{"operation","target","retain","evict"}:
            raise ValueError("unknown field")
        out=dict(operation=op)
        if op in ("UPDATE","DELETE"):
            old=at(obj.get("target"))
            out["memory_id"]=old["memory_id"]
            if op=="UPDATE":
                out["fact_text"]=fact["fact_text"]
                out["keep_source_dia_ids"]=[]
                if keep:
                    out["fact_text"]="\n".join(dict.fromkeys(old["fact_text"].splitlines()+[fact["fact_text"]]))
                    out["keep_source_dia_ids"]=[s["dia_id"] for s in old["sources"]]
        elif obj.get("target") is not None:
            raise ValueError("unexpected target")
        if obj.get("evict") is not None:
            if op!="ADD":
                raise ValueError("unexpected eviction")
            out["evict_memory_id"]=at(obj["evict"])["memory_id"]
        return compact(out)


def sentences(quote):
    """Use only independently supported statements, never promote a question by itself."""
    actor,_,body=quote.text.partition(": ")
    for part in re.split(r"(?<=[.!?])\s+",body):
        s=re.sub(r"^(?:oh|well|actually|by the way|yes|yeah)[,!]\s*","",part.strip(),flags=re.I)
        if not actor or "?" in s or re.search(r"\b(might|may|guess|maybe|perhaps|if|unsure|possibly|kidding)\b",s,re.I):
            continue
        s=re.sub(r"^I['’]ve\b","I have",s,flags=re.I)
        s=re.sub(r"^I['’]m\b","I am",s,flags=re.I)
        s=re.sub(r"^I['’]ll\b","I will",s,flags=re.I)
        if re.match(r"^(?:I |My |"+re.escape(actor)+r" )",s,re.I) and len(s.split())>=3:
            yield s


def canonical(text,actor):
    text=re.sub(r"^My ",lambda _:actor+"'s ",text,flags=re.I)
    text=re.sub(r"^I ",lambda _:actor+" ",text,flags=re.I)
    text=re.sub(r"^"+re.escape(actor)+r" (am|have|do) ",lambda m:actor+" "+dict(am="is",have="has",do="does")[m[1]]+" ",text)
    return re.findall(r"[\w']+",text.casefold().replace("’","'"))


def supported(q,claim):
    actor=q.text.partition(": ")[0]
    return (claim.casefold().startswith(actor.casefold()) and
            any(canonical(s,actor)==canonical(claim,actor) and
                bool(NEGATION.search(s))==bool(NEGATION.search(claim)) and
                NUMBER_PATTERN.findall(s)==NUMBER_PATTERN.findall(claim) for s in sentences(q)))


def absorb_prompt(q):
    actor=q.text.partition(": ")[0]
    return ("Extract one durable, independently supported statement. Replace first person with the speaker, "
            "adjust agreement, preserve every qualifier and source ID. Return only JSON "
            '{"facts":[{"dia_id":"...","fact_text":"...","fact":{"subject":"...","predicate":"...",'
            '"object":"...","attributive":0,"adverbial":0,"complement":0}}]} or {"facts":[]}.\n'
            +compact(dict(speaker=actor,dia_id=q.dia_id,statements=list(sentences(q)))))
