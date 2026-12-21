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

_SCENE_QUERY_PAT = re.compile(r"有什么|有哪些|多少|数量|几个|在哪|哪里|内容|讲了什么|说了什么|归纳|总结")
_ENUM_PAT = re.compile(r"有什么|有哪些")
_SUMMARY_PAT = re.compile(r"内容|讲了什么|说了什么|归纳|总结")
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
        """counts: {entity: n}; render: render_declaration fn. Returns emitted props.

        Disappearance semantics mirroring ChangeGate: entities present in the
        previous frame but absent now are explicitly redeclared as zero --
        silence is not zero."""
        self.frame_no += 1
        props = []
        prev = getattr(self, "_prev_counts", None) or {}
        for ent in sorted(counts):
            if ent not in self.entities:
                self.entities.append(ent)
            prop = render(ent, counts[ent])
            self.engine.ask(prop)
            props.append(prop)
        for ent in sorted(set(prev) - set(counts)):
            prop = render(ent, 0)
            self.engine.ask(prop)
            props.append(prop)
        self._prev_counts = dict(counts)
        if not hasattr(self, "timeline"):
            self.timeline = []
        self.timeline.append({"frame": self.frame_no, "counts": dict(counts)})
        return props

    def answer(self, text):
        """Returns answer dict or None if not a scene query."""
        if not self.is_scene_query(text):
            return None
        if _SUMMARY_PAT.search(text) and getattr(self, "timeline", None):
            return self._answer_summary(text)
        if _ENUM_PAT.search(text):
            return self._answer_enumeration(text)
        return self._answer_passthrough(text)

    def _answer_summary(self, text):
        """Structured aggregation over the frame timeline -- the honest offline
        version of 'what is this video about': final state, per-entity peaks with
        the frame they occurred at, and appeared-then-vanished entities. Every
        number is traceable; nothing is narrated beyond the ledger."""
        tl = self.timeline
        nframes = len(tl)
        final = tl[-1]["counts"]
        ever = {}
        for fr in tl:
            for ent, n in fr["counts"].items():
                if ent not in ever or n > ever[ent][0]:
                    ever[ent] = (n, fr["frame"])
                elif ent not in ever:
                    ever[ent] = (n, fr["frame"])
        peaks = {}
        for fr in tl:
            for ent, n in fr["counts"].items():
                if ent not in peaks or n > peaks[ent][0]:
                    peaks[ent] = (n, fr["frame"])
        present = [(e, n) for e, n in sorted(final.items()) if n > 0]
        vanished = []
        for ent in self.entities:
            final_n = final.get(ent, 0)
            peak = peaks.get(ent, (0, 0))
            if final_n == 0 and peak[0] > 0:
                vanished.append((ent, peak[0], peak[1]))
        parts = []
        if present:
            parts.append("最终画面有：" + "、".join("%s%d个" % kv for kv in present))
        peak_parts = []
        for ent, n in sorted(final.items()):
            pk = peaks.get(ent)
            if pk and pk[0] > n:
                peak_parts.append("%s峰值%d个（第%d帧）" % (ent, pk[0], pk[1]))
        for ent, (pk, pf) in sorted(peaks.items()):
            if ent in final and final.get(ent, 0) == pk:
                continue
            if final.get(ent, 0) > 0 and pk > final[ent]:
                pass
        if peak_parts:
            parts.append("峰值：" + "、".join(peak_parts))
        if vanished:
            parts.append("曾出现而后消失：" + "、".join(
                "%s（峰值%d个@第%d帧）" % v for v in vanished))
        response = "共%d帧观察。" % nframes + "；".join(parts) if parts else "共%d帧观察，无内容。" % nframes
        return {"type": "scene_answer", "query": text, "status": "summary",
                "response_text": response,
                "frames": nframes,
                "present": [{"entity": e, "count": n} for e, n in present],
                "vanished": [{"entity": e, "peak": p, "peak_frame": pf} for e, p, pf in vanished],
                "frame_no": self.frame_no}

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
