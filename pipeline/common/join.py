"""Pure decision-worker logic: offset tracking, the module join and the verdict. No I/O."""

from dataclasses import dataclass, field

from pipeline.decision import decide_verdict

SCORE_DECIMALS = 6
# How long a score whose RGCN partner never appears may hold back offset commits.
ORPHAN_TTL_S = 600.0
LOOKUP_GRACE_S = 2.0


class OffsetTracker:
    """Commit up to the lowest unsettled offset in each partition; offsets may have gaps."""

    def __init__(self):
        self._open = {}
        self._highest = {}
        self._committed = {}

    def add(self, ref):
        partition, offset = (ref[0], ref[1]), ref[2]
        self._open.setdefault(partition, set()).add(offset)
        self._highest[partition] = max(self._highest.get(partition, offset), offset)

    def settle(self, ref):
        self._open[(ref[0], ref[1])].discard(ref[2])

    def committable(self):
        """Return {partition: next offset} for partitions that advanced."""
        advanced = {}
        for partition, offsets in self._open.items():
            next_offset = min(offsets) if offsets else self._highest[partition] + 1
            if next_offset > self._committed.get(partition, -1):
                advanced[partition] = next_offset
                self._committed[partition] = next_offset
        return advanced

    def open_count(self):
        return sum(len(offsets) for offsets in self._open.values())


@dataclass
class AccountState:
    uid: str
    first_seen: float
    rgcn: float = None
    rgcn_at: float = None
    has_tweets: bool = None
    context: dict = None
    tweet: dict = None
    fused: float = None
    fused_with_tweet: bool = False
    scored_rgcn: float = None
    scored_tweet: float = None
    pending_nli: list = field(default_factory=list)
    last_nli: dict = None
    max_nli: float = None
    refs: list = field(default_factory=list)
    looked_up: bool = False


def _round(value):
    return None if value is None else round(float(value), SCORE_DECIMALS)


class JoinState:
    """Joins module and NLI scores per account and emits detection rows."""

    def __init__(self, score_fn, fused_threshold, nli_threshold, join_timeout, orphan_ttl=ORPHAN_TTL_S):
        self._score_fn = score_fn
        self._fused_threshold = fused_threshold
        self._nli_threshold = nli_threshold
        self._join_timeout = join_timeout
        self._orphan_ttl = orphan_ttl
        self._accounts = {}
        self._waiting = set()
        self.orphans_dropped = 0

    def _state(self, uid, now):
        if uid not in self._accounts:
            self._accounts[uid] = AccountState(uid=uid, first_seen=now)
        return self._accounts[uid]

    def on_module(self, message, ref, now):
        """Record a module score. Returns True if ref is already settled (a duplicate)."""
        uid = message["uid"]
        state = self._state(uid, now)
        if message["module"] == "rgcn":
            duplicate = state.fused is not None and state.scored_rgcn == message["score"]
            state.rgcn = message["score"]
            state.rgcn_at = state.rgcn_at if state.rgcn_at is not None else now
            state.has_tweets = bool(message["has_tweets"])
            state.context = message["context"]
        else:
            if state.has_tweets is False:
                return True
            duplicate = state.fused_with_tweet and state.scored_tweet == message["score"]
            state.tweet = {
                "score": message["score"],
                "tweet_lgb": message["tweet_lgb"],
                "tweet_nn": message["tweet_nn"],
            }
        if duplicate:
            return True
        state.refs.append(ref)
        self._waiting.add(uid)
        return False

    def on_nli(self, message, ref, now):
        """Record an NLI score. Returns True if ref is already settled (a duplicate)."""
        uid = message["linked_uid"]
        state = self._state(uid, now)
        last = state.last_nli
        if last and last.get("conversation_key") == message["conversation_id"] and last["score"] == _round(message["nli_score"]):
            return True
        state.pending_nli.append({"message": message, "ref": ref})
        self._waiting.add(uid)
        return False

    def lookup_candidates(self, now):
        """Accounts with scores waiting on an RGCN result that may already be in the DB."""
        return [
            uid
            for uid in self._waiting
            if self._accounts[uid].rgcn is None
            and not self._accounts[uid].looked_up
            and now - self._accounts[uid].first_seen >= LOOKUP_GRACE_S
        ]

    def seed(self, uid, stored, now):
        """Restore state from the database after a restart. stored is None if nothing exists."""
        state = self._accounts[uid]
        state.looked_up = True
        if stored is None:
            return
        if stored.get("nli_score") is not None:
            state.max_nli = max(stored["nli_score"], state.max_nli or 0.0)
            state.last_nli = {"score": stored["nli_score"], "conversation_id": stored.get("conversation_id")}
        if stored.get("rgcn_score") is None or stored.get("context") is None:
            return
        state.rgcn = stored["rgcn_score"]
        state.rgcn_at = now
        state.has_tweets = stored["has_tweets"]
        state.context = stored["context"]
        state.fused = stored.get("fusion_score")
        state.scored_rgcn = state.rgcn
        state.fused_with_tweet = stored.get("ai_text_score") is not None
        state.scored_tweet = stored.get("ai_text_score")

    def _needs_scoring(self, state, now):
        """Return 'full', 'degraded' or None."""
        if state.rgcn is None:
            return None
        has_tweet_score = bool(state.has_tweets and state.tweet)
        stale = state.fused is None or state.scored_rgcn != state.rgcn
        if has_tweet_score and (not state.fused_with_tweet or state.scored_tweet != _round(state.tweet["score"])):
            stale = True
        if not stale:
            return None
        if has_tweet_score or not state.has_tweets:
            return "full"
        if now - state.rgcn_at >= self._join_timeout:
            return "degraded"
        return None

    def tick(self, now):
        """Return (detection rows, refs settled without a row)."""
        to_score = []
        settled = []
        for uid in list(self._waiting):
            state = self._accounts[uid]
            mode = self._needs_scoring(state, now)
            if mode:
                to_score.append((state, mode))
            elif state.rgcn is None and now - state.first_seen >= self._orphan_ttl:
                self.orphans_dropped += 1
                settled.extend(state.refs)
                state.refs = []
                state.tweet = None

        if to_score:
            scores = self._score_fn(
                [
                    {
                        "rgcn": state.rgcn,
                        "has_tweets": mode == "full" and state.has_tweets,
                        "tweet": state.tweet if mode == "full" and state.has_tweets else None,
                        "context": state.context,
                    }
                    for state, mode in to_score
                ]
            )
            for (state, mode), score in zip(to_score, scores):
                with_tweet = mode == "full" and bool(state.has_tweets)
                state.fused = _round(score)
                state.fused_with_tweet = with_tweet
                state.scored_rgcn = state.rgcn
                state.scored_tweet = _round(state.tweet["score"]) if with_tweet else None

        rows = []
        modes = {state.uid: mode for state, mode in to_score}
        for uid in list(self._waiting):
            state = self._accounts[uid]
            rows.extend(self._emit(state, modes.get(uid), now))
            if not self._still_waiting(state, now):
                self._waiting.discard(uid)
        return rows, settled

    def _still_waiting(self, state, now):
        if state.pending_nli or state.refs:
            return True
        return state.rgcn is not None and self._needs_scoring(state, now) is not None

    def _emit(self, state, mode, now):
        rows = []
        pending = state.pending_nli
        nli_only_due = (
            state.fused is None
            and state.rgcn is None
            and state.looked_up
            and now - state.first_seen >= self._join_timeout
        )
        can_emit_nli = state.fused is not None and self._needs_scoring(state, now) is None

        if mode:
            nli = pending.pop(0) if pending else None
            rows.append(self._row(state, nli, mode == "degraded"))
        if pending and (can_emit_nli or nli_only_due):
            while pending:
                rows.append(self._row(state, pending.pop(0), state.fused is not None and state.has_tweets and not state.fused_with_tweet))
        return rows

    def _row(self, state, nli, degraded):
        # An NLI-only row must not settle a tweet score still waiting for its RGCN partner.
        refs = []
        if state.fused is not None:
            refs = state.refs
            state.refs = []
        conversation = None
        conversation_id = None
        details = None
        nli_score = None
        if nli is not None:
            refs = refs + [nli["ref"]]
            message = nli["message"]
            nli_score = _round(message["nli_score"])
            state.max_nli = max(nli_score, state.max_nli if state.max_nli is not None else nli_score)
            conversation = {"partner_uid": message["partner_uid"], "pairs": message.get("pairs", [])}
            state.last_nli = {
                "score": nli_score,
                "conversation_key": message["conversation_id"],
                "partner_uid": message["partner_uid"],
                "conversation_id": None,
            }
            details = {
                "record_id": message.get("record_id"),
                "n_pairs": message.get("n_pairs"),
                "pairs": message.get("pairs", []),
                "event_time": message.get("event_time"),
            }
        elif state.last_nli is not None:
            nli_score = state.last_nli["score"]
            conversation_id = state.last_nli.get("conversation_id")
            if state.last_nli.get("partner_uid"):
                conversation = {"partner_uid": state.last_nli["partner_uid"], "pairs": []}

        verdict = decide_verdict(state.fused, state.max_nli, self._fused_threshold, self._nli_threshold)
        return {
            "uid": state.uid,
            "rgcn_score": state.rgcn,
            "ai_text_score": state.scored_tweet,
            "fusion_score": state.fused,
            "nli_score": nli_score,
            "final_verdict": verdict,
            "conversation": conversation,
            "conversation_id": conversation_id,
            "degraded": degraded,
            "details": details,
            "refs": refs,
        }

    def waiting_count(self):
        return len(self._waiting)
