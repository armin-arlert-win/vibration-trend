#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads every *.in ({"timestamps": [...], "values": [...]}) in
MAKEFUN_INPUT_DIR (default /input) and writes {"label", "onset_time"}
to the matching *.out in MAKEFUN_OUTPUT_DIR (default /output).

Method (pure stdlib, O(n log n)):
  1. Work in log10 space. Drop low inactive ("floor") readings with a
     local-level test, then drop long low stretches that sit >=8x below
     a neighbouring level (inactive periods) -- a leading low stretch
     only mildly below what follows is the baseline and survives.
  2. Smooth the active series with a rolling 80th percentile (robust to
     isolated glitches and to recurring two-level operation) and a
     3-point median of it; a trailing 3-point median of the raw values
     (no look-ahead) is used for onset walks. Noise is the spread of
     the upper operating level inside short windows.
  3. Apply the brief's data rules (A: <15 active readings, B: span <14d)
     -> insufficient_data.
  4. Changepoints are scanned on time-binned levels (100 bins, 75th
     percentile per bin) with segment MEDIANS -- a mean would let one
     far-future jump fake a split anywhere -- keeping only LOCALISED
     ones: the level just before and just after the split must differ
     by at least half the segment difference. Consecutive splits merge
     into one transition cluster.
  5. Process the latest cluster first: if its onset confirms (>=6
     readings spanning >=10d before, >=7 spanning >=14d after), it is
     the change -- unless an earlier cluster is part of the same
     gradual rise (no sharp flat-after jump between them), in which
     case the earlier onset is the true start. If the latest cannot be
     confirmed, an earlier cluster may still count, but only on the
     readings before the later departure, and only if its plateau was
     stable there; a short spike is still tried before giving up;
     otherwise insufficient_data (rules C / the ambiguous zone).
  6. Shape: tail back at the old level with a multi-day, multi-reading
     elevation -> spike_recovery; post-onset slope still climbing ->
     sustained_rise; otherwise step_stable. Fallbacks: short spike
     (peak + recovery), whole-series trend (gradual rise with no sharp
     break), else no_change.
  7. Onset: walk back from the changepoint on the trailing median while
     it stays above the level halfway from the pre level to the post
     level. For a rise, refine to the elbow where the local slope first
     reaches the post-onset slope.
"""

import bisect
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small numeric helpers (stdlib only) -------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile_sorted(s, q):
    """q-quantile of an already sorted list (nearest-rank)."""
    if not s:
        return 0.0
    k = int(q * len(s))
    if k >= len(s):
        k = len(s) - 1
    return s[k]


def mad_sigma(xs):
    """Robust sigma from median absolute deviation."""
    if len(xs) < 3:
        return 0.0
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def ols_slope(xs, ys):
    """Least-squares slope and its standard error."""
    n = len(xs)
    if n < 3:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    dof = max(n - 2, 1)
    s2 = sum(r * r for r in resid) / dof
    se = math.sqrt(s2 / sxx) if s2 > 0 else 0.0
    return slope, se


# --- stage 1: active readings ------------------------------------------

def local_floor_filter(t, lv):
    """Drop readings far below their local level (interleaved floor /
    isolated low glitches). A reading survives when it is within 6x of
    the 75th percentile of its +-8 neighbours in log space."""
    n = len(t)
    keep = []
    for i in range(n):
        lo = max(0, i - 8)
        hi = min(n, i + 9)
        win = sorted(lv[lo:hi])
        level = quantile_sorted(win, 0.75)
        if lv[i] >= level - math.log10(6.0):
            keep.append(i)
    return keep


def uniform_bins(t, lv, idx, nb=60):
    """Per-bin 75th percentile of log values on a uniform time grid;
    None for empty bins. Returns (levels, t0, width)."""
    if not idx:
        return [], 0.0, 1.0
    t0, t1 = t[idx[0]], t[idx[-1]]
    span = t1 - t0
    if span <= 0:
        return [median([lv[i] for i in idx])], t0, 1.0
    width = span / nb
    bins = [[] for _ in range(nb)]
    for i in idx:
        b = int((t[i] - t0) / width)
        if b >= nb:
            b = nb - 1
        bins[b].append(lv[i])
    out = []
    for b in bins:
        out.append(quantile_sorted(sorted(b), 0.75) if b else None)
    return out, t0, width


def stretch_floor_filter(t, lv, idx):
    """Drop long low stretches (>=3 time bins) that sit >=8x below a
    neighbouring level: inactive periods logging floor readings. The
    reference level is the 75th percentile of bin levels, so a long
    low baseline does not drag it down; a low stretch is only dropped
    when a side outside it is >=8x higher, so a genuinely low baseline
    (mildly below what follows) and a gradual rise survive."""
    if len(idx) < 12:
        return idx
    bl, t0, width = uniform_bins(t, lv, idx)
    nb = len(bl)
    vals = [x for x in bl if x is not None]
    if len(vals) < 12:
        return idx
    ref_all = quantile_sorted(sorted(vals), 0.75)
    low_thr = ref_all - math.log10(5.0)
    drop = set()
    # runs of consecutive non-empty low bins (empty bins -- gaps with
    # no readings -- do not break a run)
    nonempty = [(j, x) for j, x in enumerate(bl) if x is not None]
    k = 0
    while k < len(nonempty):
        if nonempty[k][1] >= low_thr:
            k += 1
            continue
        j = k
        while j < len(nonempty) and nonempty[j][1] < low_thr:
            j += 1
        run = nonempty[k:j]
        before = [x for _, x in nonempty[max(0, k - 5):k]]
        after = [x for _, x in nonempty[j:min(len(nonempty), j + 5)]]
        run_med = median([x for _, x in run])
        sides = []
        if before:
            sides.append(median(before))
        if after:
            sides.append(median(after))
        if sides and max(sides) > run_med + math.log10(8.0) \
                and (len(run) >= 3 or len(sides) == 2):
            for bidx, _x in run:
                drop.add(bidx)
        k = j
    if not drop:
        return idx
    out = []
    for i in idx:
        b = int((t[i] - t0) / width)
        if b >= nb:
            b = nb - 1
        if b not in drop:
            out.append(i)
    return out if len(out) >= 4 else idx


# --- stage 2: smoothed baseline ----------------------------------------

def rolling_q80(lv, half=3):
    """Centred rolling 80th percentile of the log values."""
    n = len(lv)
    out = [0.0] * n
    win = sorted(lv[:min(n, half + 1)])
    for i in range(n):
        out[i] = quantile_sorted(win, 0.80)
        j_out = i - half
        j_in = i + half + 1
        if j_out >= 0:
            del win[bisect.bisect_left(win, lv[j_out])]
        if j_in < n:
            bisect.insort(win, lv[j_in])
    return out


# --- stage 3: classification -------------------------------------------

class Series(object):
    def __init__(self, t_raw, v_raw):
        self.t = list(t_raw)
        self.lv = [math.log10(x) if x > 0 else -9.0 for x in v_raw]
        idx = local_floor_filter(self.t, self.lv)
        idx = stretch_floor_filter(self.t, self.lv, idx)
        self.ta = [self.t[i] for i in idx]
        self.la = [self.lv[i] for i in idx]
        self.m = len(self.ta)
        self.span = (self.ta[-1] - self.ta[0]) if self.m else 0.0
        self.b = rolling_q80(self.la) if self.m else []
        self.bs = [median(self.b[max(0, i - 1):min(self.m, i + 2)])
                   for i in range(self.m)] if self.m else []
        # Trailing 3-point median of the raw active log values: no
        # look-ahead, so a walk-back onset cannot leak across a sparse
        # gap (a centred window would smear a jump backwards by days).
        self.bt = [median(self.la[max(0, i - 2):i + 1])
                   for i in range(self.m)] if self.m else []
        # noise of the upper operating level: spread of the values
        # above each short window's median, halved
        spreads = []
        for i in range(self.m):
            w = sorted(self.la[max(0, i - 3):min(self.m, i + 4)])
            if len(w) < 4:
                continue
            med = median(w)
            up = [x for x in w if x >= med]
            if len(up) >= 2:
                spreads.append(max(up) - min(up))
        if spreads:
            self.sig = min(max(median(spreads) * 0.75, 0.01), 0.04)
        else:
            self.sig = 0.02
        # binned levels (100 bins) for the changepoint scan
        bl100, bt0, bw = uniform_bins(self.ta, self.la,
                                      list(range(self.m)), nb=100)
        self.bin_t = [bt0 + (j + 0.5) * bw for j, x in enumerate(bl100)
                      if x is not None]
        self.bin_l = [x for x in bl100 if x is not None]
        self.bin_w = bw
        # noise of the binned levels (for the scan's t-statistic)
        if len(self.bin_l) >= 8:
            d = [self.bin_l[i + 1] - self.bin_l[i]
                 for i in range(len(self.bin_l) - 1)]
            self.sig_bin = min(max(mad_sigma(d) / math.sqrt(2.0), 0.01),
                               0.05)
        else:
            self.sig_bin = 0.02
        # 60-bin levels for pre/tail levels
        self.bl, self.bt0, self.bw = uniform_bins(
            self.ta, self.la, list(range(self.m)))

    def level_before(self, frac=0.20):
        vals = [x for j, x in enumerate(self.bl)
                if x is not None
                and self.bt0 + (j + 0.5) * self.bw
                <= self.ta[0] + frac * self.span]
        return median(vals) if vals else (self.b[0] if self.b else 0.0)

    def level_after(self, frac=0.85):
        vals = [x for j, x in enumerate(self.bl)
                if x is not None
                and self.bt0 + (j + 0.5) * self.bw
                >= self.ta[0] + frac * self.span]
        return median(vals) if vals else (self.b[-1] if self.b else 0.0)

    def all_splits(self, min_d=0.05):
        """Localised changepoints on the binned levels: segment
        MEDIANS differ by >= min_d with t >= 4, AND the level just
        before vs just after the split differs by >= half the segment
        difference. Returns [(bin_k, mu1, mu2, tstat, d_local)] sorted
        by time."""
        lv = self.bin_l
        n = len(lv)
        out = []
        if n < 10:
            return out
        for k in range(5, n - 5):
            mu1 = median(lv[:k])
            mu2 = median(lv[k:])
            d = mu2 - mu1
            if abs(d) < min_d:
                continue
            se = 1.253 * self.sig_bin * math.sqrt(1.0 / k
                                                  + 1.0 / (n - k))
            if se <= 0:
                continue
            ts = abs(d) / se
            if ts < 4.0:
                continue
            a = median(lv[max(0, k - 3):k])
            c = median(lv[k + 1:min(n, k + 4)])
            d_loc = c - a
            if (d > 0 and d_loc < 0.5 * d) or \
               (d < 0 and d_loc > 0.5 * d):
                continue
            out.append((k, mu1, mu2, ts, d_loc))
        return out

    def clusters(self, cands, max_days=5.0):
        """Merge splits close in bin time; representative is the one
        with the largest local jump. Splits far apart in time are
        different transitions even when few readings lie between."""
        if not cands:
            return []
        groups = [[cands[0]]]
        for c in cands[1:]:
            prev = groups[-1][-1]
            if self.bin_t[c[0]] - self.bin_t[prev[0]] <= max_days:
                groups[-1].append(c)
            else:
                groups.append([c])
        reps = []
        for g in groups:
            reps.append(max(g, key=lambda c: abs(c[4])))
        return reps

    def point_index(self, tval):
        """First active index with time >= tval."""
        return bisect.bisect_left(self.ta, tval)

    def confirmed(self, onset):
        pre = [x for x in self.ta if x < onset]
        post = [x for x in self.ta if x >= onset]
        if len(pre) < 6 or len(post) < 7:
            return False
        if pre[-1] - pre[0] < 10.0:
            return False
        if post[-1] - post[0] < 14.0:
            return False
        return True

    def truncated_confirmed(self, onset, later_onset):
        pre = [x for x in self.ta if x < onset]
        post = [x for x in self.ta if onset <= x < later_onset]
        if len(pre) < 6 or len(post) < 7:
            return False
        if pre[-1] - pre[0] < 10.0:
            return False
        if post[-1] - post[0] < 14.0:
            return False
        return True

    def sharp_jump_inside(self, t_lo, t_hi, min_d=0.20):
        """True if, inside [t_lo, t_hi), the binned level jumps sharply
        and then stays flat (a new plateau) rather than keeps rising.
        Runs on the ~100 binned levels, so it is O(bins)."""
        lo = bisect.bisect_left(self.bin_t, t_lo)
        hi = bisect.bisect_left(self.bin_t, t_hi)
        if hi - lo < 5:
            return False
        lv = self.bin_l
        for i in range(lo + 1, hi):
            a = median(lv[max(lo, i - 3):i])
            c = median(lv[i + 1:min(hi, i + 4)])
            dj = c - a
            if abs(dj) < min_d:
                continue
            # sustained? level after stays up for the next bins
            nxt = lv[i + 1:min(hi, i + 6)]
            if not nxt:
                continue
            if dj > 0 and median(nxt) < a + 0.5 * dj:
                continue
            if dj < 0 and median(nxt) > a + 0.5 * dj:
                continue
            # flat after the jump? slope over the next few bins (not
            # all the way to t_hi, where a later jump may live)
            j2 = min(hi, i + 8)
            if j2 - (i + 1) >= 4:
                xs = self.bin_t[i + 1:j2]
                ys = lv[i + 1:j2]
                slope, _se = ols_slope(xs, ys)
                if slope * (self.bin_t[j2 - 1] - self.bin_t[i + 1]) < 0.08:
                    return True
            else:
                after = lv[i + 1:min(hi, i + 4)]
                end = lv[max(i + 1, hi - 3):hi]
                if after and end and abs(median(end)
                                         - median(after)) < 0.08:
                    return True
        return False

    def rising_between(self, t_lo, t_hi, min_rise=0.08):
        xs = [self.bin_t[i] for i in range(len(self.bin_t))
              if t_lo <= self.bin_t[i] < t_hi]
        ys = [self.bin_l[i] for i in range(len(self.bin_t))
              if t_lo <= self.bin_t[i] < t_hi]
        if len(xs) < 5:
            return False
        s, _ = ols_slope(xs, ys)
        return s * (t_hi - t_lo) >= min_rise

    def walkback_onset(self, k, mu1, mu2, frac=0.5):
        """Onset by walking back from active index k on the trailing
        median while it stays above mu1 + frac*(mu2-mu1); interpolate
        the crossing."""
        if self.m == 0 or mu2 <= mu1:
            return self.ta[k] if self.m else None
        thr = mu1 + frac * (mu2 - mu1)
        j = k
        while j > 0 and self.bt[j] > thr:
            j -= 1
        if j >= k:
            return self.ta[k]
        if self.bt[j + 1] <= self.bt[j]:
            return self.ta[j + 1]
        f = (thr - self.bt[j]) / (self.bt[j + 1] - self.bt[j])
        f = min(max(f, 0.0), 1.0)
        o = self.ta[j] + f * (self.ta[j + 1] - self.ta[j])
        return min(max(o, self.ta[0]), self.ta[-1])

    def slope_elbow_onset(self, o_prov):
        """Onset of a rise: first time the local slope of the centred
        smoothed series (wide +-10-point windows, sustained over the
        next 5 windows) reaches the post-onset slope."""
        if self.m < 30:
            return o_prov
        slopes = []
        for i in range(self.m):
            lo = max(0, i - 5)
            hi = min(self.m, i + 6)
            s, _ = ols_slope(self.ta[lo:hi], self.bs[lo:hi])
            slopes.append(s)
        n_pre = max(5, int(0.25 * self.m))
        s_base = median(slopes[:n_pre])
        xs = [self.ta[i] for i in range(self.m) if self.ta[i] >= o_prov]
        ys = [self.bs[i] for i in range(self.m) if self.ta[i] >= o_prov]
        s_post, _ = ols_slope(xs, ys) if len(xs) >= 5 else (0.0, 0.0)
        if s_post <= s_base:
            return o_prov
        thr = s_base + 0.4 * (s_post - s_base)
        # level gate: the elbow must also have departed from the
        # initial level by 10% of the total rise, so pre-onset drift
        # alone cannot trigger it
        gate = self.level_before(0.20) + 0.1 * (
            self.level_after(0.85) - self.level_before(0.20))
        for i in range(self.m):
            if self.ta[i] - self.ta[0] < 10.0:
                continue
            if slopes[i] > thr and median(slopes[i:i + 5]) > thr \
                    and self.bs[i] > gate:
                return min(max(self.ta[i], self.ta[0]), self.ta[-1])
        return o_prov

    def spike_supported(self, o, mu1, pk, t_hi=None):
        """A genuine spike is a multi-reading, multi-day elevation:
        the trailing median must stay above the halfway level in one
        contiguous run spanning at least 2 days after the onset.
        Scattered glitches (isolated high readings) fail: their runs
        are a fraction of a day."""
        thr = mu1 + 0.5 * (pk - mu1)
        best = 0.0
        run_start = None
        prev = None
        for i in range(self.m):
            if self.ta[i] < o:
                continue
            if t_hi is not None and self.ta[i] >= t_hi:
                break
            if self.bt[i] >= thr:
                if run_start is None:
                    run_start = self.ta[i]
                prev = self.ta[i]
            else:
                if run_start is not None:
                    best = max(best, prev - run_start)
                    run_start = None
        if run_start is not None:
            best = max(best, prev - run_start)
        return best >= 2.0

    def shape(self, o, mu1):
        """Shape of a confirmed change with onset o and pre level mu1.
        Returns (label, onset)."""
        tail = self.level_after(0.85)
        pk = max([self.bt[i] for i in range(self.m)
                  if self.ta[i] >= o] or [mu1])
        if (pk - mu1 >= max(0.09, 4.0 * self.sig)
                and (pk - tail) >= 0.6 * (pk - mu1)
                and self.spike_supported(o, mu1, pk)):
            return "spike_recovery", o
        xs = [self.ta[i] for i in range(self.m) if self.ta[i] >= o]
        ys = [self.b[i] for i in range(self.m) if self.ta[i] >= o]
        if len(xs) >= 5:
            slope, se = ols_slope(xs, ys)
            se_eff = se * math.sqrt(7.0)
            if slope * (self.ta[-1] - o) >= 0.15 and (
                    (se_eff > 0 and slope / se_eff >= 3.0)
                    or se_eff == 0):
                o2 = self.slope_elbow_onset(o)
                if self.confirmed(o2):
                    return "sustained_rise", o2
                return "sustained_rise", o
        return "step_stable", o

    def shape_truncated(self, o, later_o, mu1):
        seg = [self.b[i] for i in range(self.m)
               if o <= self.ta[i] < later_o]
        if not seg:
            return "step_stable", o
        tail_tr = median(seg[int(0.75 * len(seg)):])
        pk = max(seg)
        if (pk - mu1 >= max(0.09, 4.0 * self.sig)
                and (pk - tail_tr) >= 0.6 * (pk - mu1)
                and self.spike_supported(o, mu1, pk, t_hi=later_o)):
            return "spike_recovery", o
        xs = [self.ta[i] for i in range(self.m)
              if o <= self.ta[i] < later_o]
        ys = [self.b[i] for i in range(self.m)
              if o <= self.ta[i] < later_o]
        if len(xs) >= 5:
            s, _ = ols_slope(xs, ys)
            if s * (later_o - o) >= 0.15:
                return "sustained_rise", o
        return "step_stable", o

    def spike_fallback(self):
        """A short elevation with recovery, no clean changepoint."""
        pre = self.level_before(0.20)
        tail = self.level_after(0.85)
        pk_i = max(range(self.m), key=lambda i: self.bt[i])
        pk = self.bt[pk_i]
        if not (pk - pre >= max(0.09, 4.0 * self.sig)
                and (pk - tail) >= 0.6 * (pk - pre)):
            return None
        o = self.walkback_onset(pk_i, pre, pk)
        if o is None or not self.confirmed(o):
            return None
        if not self.spike_supported(o, pre, pk):
            return None
        post_b = [self.b[i] for i in range(self.m) if self.ta[i] >= o]
        if post_b and max(post_b) >= pre + max(0.09, 4.0 * self.sig):
            return ("spike_recovery", o)
        return None

    def trend_fallback(self):
        """Gradual rise with no sharp break: slope of binned levels."""
        xs, ys = [], []
        for j, x in enumerate(self.bl):
            if x is not None:
                xs.append(self.bt0 + (j + 0.5) * self.bw)
                ys.append(x)
        if len(xs) < 5:
            return None
        slope, se = ols_slope(xs, ys)
        if slope > 0 and slope * self.span >= 0.22:
            o = self.slope_elbow_onset(self.ta[0] + 0.3 * self.span)
            if self.confirmed(o):
                return ("sustained_rise", o)
            return ("insufficient_data", None)
        return None

    def classify(self):
        if self.m < 15:
            return "insufficient_data", None
        if self.span < 14.0:
            return "insufficient_data", None
        ups = [c for c in self.all_splits() if c[2] > c[1]]
        clus = self.clusters(ups)
        if clus:
            lk, mu1, mu2, _ts, _dl = clus[-1]
            kpt = self.point_index(self.bin_t[lk] - self.bin_w / 2)
            if kpt >= self.m:
                kpt = self.m - 1
            o = self.walkback_onset(kpt, mu1, mu2)
            if self.confirmed(o):
                lab, oo = self.shape(o, mu1)
                # an earlier cluster that is part of the same gradual
                # rise (earliest first) owns the onset
                for ek, emu1, emu2, _et, _ed in clus[:-1]:
                    ekpt = self.point_index(self.bin_t[ek] - self.bin_w / 2)
                    if ekpt >= self.m:
                        ekpt = self.m - 1
                    eo = self.walkback_onset(ekpt, emu1, emu2)
                    if eo is None or eo >= o:
                        continue
                    if not self.confirmed(eo):
                        continue
                    if self.sharp_jump_inside(eo, o):
                        continue
                    if not self.rising_between(eo, o):
                        continue
                    lab2, oo2 = self.shape(eo, emu1)
                    if lab2 == "sustained_rise":
                        return lab2, oo2
                return lab, oo
            # latest cannot be confirmed: an earlier cluster may still
            # count on the readings before the later departure, if its
            # plateau was stable there
            for ek, emu1, emu2, _et, _ed in reversed(clus[:-1]):
                ekpt = self.point_index(self.bin_t[ek] - self.bin_w / 2)
                if ekpt >= self.m:
                    ekpt = self.m - 1
                eo = self.walkback_onset(ekpt, emu1, emu2)
                if eo is None or eo >= o:
                    continue
                if not self.truncated_confirmed(eo, o):
                    continue
                if self.sharp_jump_inside(eo, o):
                    continue
                return self.shape_truncated(eo, o, emu1)
            # a short spike is still tried before giving up
            sp = self.spike_fallback()
            if sp is not None:
                return sp
            return "insufficient_data", None

        sp = self.spike_fallback()
        if sp is not None:
            return sp
        tr = self.trend_fallback()
        if tr is not None:
            return tr
        return "no_change", None


def classify(t_raw, v_raw):
    try:
        return Series(t_raw, v_raw).classify()
    except Exception:
        return "insufficient_data", None


# --- driver ------------------------------------------------------------

def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if len(argv) > 1:
        files = [(os.path.basename(p)[:-3], p) for p in argv[1:]
                 if p.endswith(".in")]
        out_dir = os.path.dirname(argv[1]) or "."
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        files = [(nm[:-3], os.path.join(in_dir, nm)) for nm in names
                 if nm.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for stem, path in files:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
