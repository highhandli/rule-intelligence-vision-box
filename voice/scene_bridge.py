# -*- coding: utf-8 -*-
"""Scene bridge: vision propositions <-> voice queries over the r7 session engine.

The engine honestly refuses enumeration queries ("房间里有什么" is outside the
auditable quantitative rule domain -- verified empirically). But enumeration at
the perceptual periphery is legal: the perception vocabulary is closed. So the
bridge fans enumeration out into per-entity count queries -- every number in the
composed answer is the engine's own recall, with lineage turns attached.

Freshness honesty: answers carry the observation provenance ("第N轮观察").
Absence of updates is not evidence of persistence; the bridge never claims
current presence, only "as of the observation at turn N".
"""
import re

_SCENE_QUERY_PAT = re.compile(r"有什么|有哪些|多少|数量|几个|在哪|哪里")
_ENUM_PAT = re.compile(r"有什么|有哪些")
_COUNT_Q_PAT = re.compile(r"(.+?)(?:的数量)?(?:是多少|有多少|有几个)")
_ANS_PAT = re.compile(r"(\d+)个（绑定第(\d+)轮输入）")


class SceneBridge(object):
    def __init__(self, engine):
        self.engine = engine
        self.entities = []       # entities ever declared, first-seen order
        self.frame_no = 0

    def is_scene_query(self, text):
        return bool(_SCENE_QUERY_PAT.search(text))

    def ingest_counts(self, counts, render):
        """counts: {entity: n}; render: render_declaration fn. Returns emitted props."""
        self.frame_no += 1
        props = []
        for ent in sorted(counts):
            if ent not in self.entities:
                self.entities.append(ent)
            prop = render(ent, counts[ent])
            self.engine.ask(prop)
            props.append(prop)
        return props

    def answer(self, text):
        """Returns answer dict or None if not a scene query."""
        if not self.is_scene_query(text):
            return None
        if _ENUM_PAT.search(text):
            return self._answer_enumeration(text)
        return self._answer_passthrough(text)

    def _answer_enumeration(self, text):
        items = []
        for ent in self.entities:
            r = self.engine.ask(ent + "的数量是多少？")
            m = _ANS_PAT.search(getattr(r, "text", "") or "")
            if m and int(m.group(1)) > 0:
                items.append((ent, int(m.group(1)), int(m.group(2))))
        if not items:
            return {"type": "scene_answer", "query": text, "status": "empty_scene",
                    "response_text": "画面观察中没有记录到任何物体",
                    "items": [], "frame_no": self.frame_no}
        parts = ["%s%d个" % (ent, n) for ent, n, _turn in items]
        response = "画面中有：" + "、".join(parts) + "（第%d帧观察）" % self.frame_no
        return {"type": "scene_answer", "query": text, "status": "answered",
                "response_text": response,
                "items": [{"entity": e, "count": n, "turn": t} for e, n, t in items],
                "frame_no": self.frame_no}

    def _answer_passthrough(self, text):
        q = text if text.endswith("？") else text + "？"
        r = self.engine.ask(q)
        rtext = getattr(r, "text", "") or ""
        return {"type": "scene_answer", "query": text, "status": "engine_passthrough",
                "response_text": rtext, "frame_no": self.frame_no}
