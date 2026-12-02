"""Everything a model may look at when answering a query (user u, time t).

Strictly *before t*: the user's past interactions, and models fit on the training window.
At t itself, only what a live platform would show: which streamers are live, how many
people were watching at the previous snapshot (t-1, before our user joined), and how long
each broadcast has been running.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import P1, PROC, STEPS_PER_HOUR


class Context:
    def __init__(self):
        self.df = pd.read_parquet(PROC / "interactions.parquet")
        self.q = pd.read_parquet(PROC / "queries.parquet")
        av = np.load(PROC / "avail.npz")
        self.av_ptr, self.av_item = av["ptr"], av["item"]
        self.av_view, self.av_age = av["viewers"], av["age"]
        self.NV = int(self.df.item.max()) + 1
        self.NU = int(self.df.user.max()) + 1
        self.train = self.df[self.df.start < P1]
        self._build_history()
        self._build_item_models()

    # ------------------------------------------------------------ candidates at time t
    def live(self, t):
        """Live streamers at step t (sorted ids), their viewer counts at t-1, broadcast age at t."""
        a, b = self.av_ptr[t], self.av_ptr[t + 1]
        items = self.av_item[a:b]
        pa, pb = self.av_ptr[t - 1], self.av_ptr[t]
        prev_items, prev_view = self.av_item[pa:pb], self.av_view[pa:pb]
        pos = np.minimum(np.searchsorted(prev_items, items), max(len(prev_items) - 1, 0))
        viewers_prev = np.where(prev_items[pos] == items, prev_view[pos], 0) if len(prev_items) else 0 * items
        return items, viewers_prev.astype(np.float32), self.av_age[a:b].astype(np.float32)

    # ------------------------------------------------------------ per-query history aggregates
    def _build_history(self):
        q, df = self.q, self.df
        h = df[["user", "start", "stop", "item"]].merge(q[["qid", "user", "t"]], on="user")
        h = h[h.start < h.t].sort_values(["qid", "start", "stop"])
        h["dur"] = h.stop - h.start
        h["rank_from_end"] = h.groupby("qid").cumcount(ascending=False)       # 0 = most recent
        g = h.groupby(["qid", "item"]).agg(cnt=("start", "size"), last_stop=("stop", "max"),
                                           watch=("dur", "sum"),
                                           cnt16=("rank_from_end", lambda r: int((r < 16).sum())),
                                           recency_rank=("rank_from_end", "min")).reset_index()
        tot = h.groupby("qid").dur.sum()
        g["watch_share"] = g.watch / g.qid.map(tot)
        g = g.sort_values(["qid", "item"])
        self.h_ptr = np.searchsorted(g.qid.values, np.arange(len(q) + 1))
        self.h = {c: g[c].values for c in ["item", "cnt", "cnt16", "last_stop", "watch_share", "recency_rank"]}
        self.last_item = h.groupby("qid").item.last().reindex(q.qid).values          # most recent streamer
        self.last_items = h[h.rank_from_end < 20].groupby("qid").item.unique()      # up to 20 recent distinct

    def history(self, qid):
        a, b = self.h_ptr[qid], self.h_ptr[qid + 1]
        return {k: v[a:b] for k, v in self.h.items()}

    # ------------------------------------------------------------ item-item models fit on train
    def _build_item_models(self):
        tr = self.train.sort_values(["user", "start", "stop"])
        self.pop_train = np.bincount(tr.item, minlength=self.NV).astype(np.float32)

        # first-order Markov chain over consecutive streamers of a user: P(next = j | last = i)
        same_u = tr.user.values[1:] == tr.user.values[:-1]
        a, b = tr.item.values[:-1][same_u], tr.item.values[1:][same_u]
        M = sp.csr_matrix((np.ones(len(a), np.float32), (a, b)), shape=(self.NV, self.NV))
        M.sum_duplicates()
        out = np.asarray(M.sum(1)).ravel()
        self.markov = sp.diags(1.0 / np.maximum(out, 1)) @ M                      # row-normalized

        # Jaccard similarity between streamers from their sets of (train) viewers
        ui = tr[["user", "item"]].drop_duplicates()
        X = sp.csr_matrix((np.ones(len(ui), np.float32), (ui.item, ui.user)), shape=(self.NV, self.NU))
        self.n_viewers = np.asarray(X.sum(1)).ravel()
        self.cooc = (X @ X.T).tocsr()                                            # |U_i ∩ U_j|
        self.cooc.data[self.cooc.data < 2] = 0       # one shared viewer is noise; also keeps it fast
        self.cooc.eliminate_zeros()

    def jaccard_max(self, hist_items, cand, exclude_self=False):
        """For each candidate: max Jaccard similarity to any of the user's recent streamers.

        A streamer is perfectly similar to itself, so with exclude_self=False a recently watched
        candidate scores 1 (classic item-to-item CF, used as a baseline). The ranker uses
        exclude_self=True so this feature only says "similar to *other* streamers you watch",
        leaving repeat information to the history features.
        """
        if len(hist_items) == 0:
            return np.zeros(len(cand), np.float32)
        rows = self.cooc[hist_items]                                     # |H| x NV sparse
        r = rows.tocoo()
        inter = r.data
        union = self.n_viewers[hist_items][r.row] + self.n_viewers[r.col] - inter
        sim = inter / np.maximum(union, 1)
        if exclude_self:
            sim = np.where(np.asarray(hist_items)[r.row] == r.col, 0.0, sim)
        best = np.zeros(self.NV, np.float32)
        np.maximum.at(best, r.col, sim)
        return best[cand]

    def markov_prob(self, last, cand):
        if last < 0 or np.isnan(last):
            return np.zeros(len(cand), np.float32)
        row = self.markov[int(last)]
        dense = np.zeros(self.NV, np.float32)
        dense[row.indices] = row.data
        return dense[cand]


def history_features(ctx, qid, t, cand):
    """Dense per-candidate history features (zeros for streamers never watched)."""
    hs = ctx.history(qid)
    n = len(cand)
    cnt = np.zeros(n, np.float32); cnt16 = np.zeros(n, np.float32)
    share = np.zeros(n, np.float32); hours = np.full(n, np.nan, np.float32)
    rrank = np.full(n, np.nan, np.float32)
    if len(hs["item"]):
        pos = np.searchsorted(cand, hs["item"])
        pos_c = np.minimum(pos, n - 1)
        m = cand[pos_c] == hs["item"]                     # past streamers that are live now
        p = pos_c[m]
        cnt[p] = hs["cnt"][m]; cnt16[p] = hs["cnt16"][m]; share[p] = hs["watch_share"][m]
        hours[p] = np.maximum(t - hs["last_stop"][m], 0) / STEPS_PER_HOUR
        rrank[p] = hs["recency_rank"][m]
    return {"cnt": cnt, "cnt16": cnt16, "watch_share": share, "hours_since": hours, "recency_rank": rrank}
