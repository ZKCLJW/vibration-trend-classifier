"""Vibration trend classification and onset estimation.

Reads one JSON case {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR.  Python standard library only,
fully deterministic.

Method
------
1. Split off low "floor" readings logged while the sensor is inactive
   (a low cluster separated from the active values by a large
   multiplicative gap).
2. Apply the insufficient-data rules A (fewer than 15 active readings)
   and B (active span under 14 days).
3. Drop isolated glitches from the shape series (their timestamps still
   count for the A/B/C bookkeeping).
4. In log space, smooth with a rolling median, bin the series, and fit
   competing piecewise models by least squares with prefix sums:
   flat, step (two levels), rise (level then linear climb) and spike
   (level, elevated block, recovered level).  The winning model's size
   of effect must clear a noise-adaptive threshold.
5. Onset is refined on the full cleaned series as a threshold crossing,
   reported as the midpoint of the bracketing readings.
6. Rule C: an unconfirmed upward departure confined to the last few
   readings and the last few days is insufficient_data.
"""

import json
import math
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(xs, half):
    n = len(xs)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(xs[lo:hi]))
    return out


def find_floor(values):
    """Threshold at/below which readings are inactive floor logs, or None."""
    n = len(values)
    if n < 8:
        return None
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    best = None
    for i in range(n - 1):
        if sv[i] <= 0:
            continue
        ratio = sv[i + 1] / sv[i]
        if ratio < 2.0:
            continue
        low = sv[: i + 1]
        high = sv[i + 1:]
        if median(high) / median(low) < 3.0:
            continue
        tight = low[-1] / low[0]
        if not ((tight <= 3.0 and ratio >= 2.0) or (tight <= 8.0 and ratio >= 4.0)):
            continue
        lr = math.log(ratio)
        if best is None or lr > best[0]:
            best = (lr, i)
    if best is not None:
        return sv[best[1]]
    # Fallback: low readings that bridge the gap (a few intermediate lows)
    # defeat the gap test.  Try a cut at 45% of the upper region's median,
    # but refuse it when the removed readings look like a genuine early
    # baseline: all early, tight, populous and long-spanning.
    upper = sv[int(n * 0.6):]
    cand = 0.45 * median(upper)
    low_idx = [i for i in range(n) if values[i] <= cand]
    if not low_idx or len(low_idx) >= n - 4:
        return None
    low_vals = [values[i] for i in low_idx]
    if median(low_vals) > 0.8 * cand:
        return None
    lt = [i for i in low_idx]
    all_early = max(lt) < int(n * 0.6)
    tight = max(low_vals) / min(low_vals) <= 2.5
    # timestamps are not available here; use positions as a span proxy
    if all_early and tight and len(low_idx) >= 6:
        return None
    return cand


class Prefix:
    """Weighted prefix sums over binned points for O(1) segment SSE."""

    def __init__(self, w, tt, yy):
        n = len(w)
        self.w = [0.0] * (n + 1)
        self.t = [0.0] * (n + 1)
        self.y = [0.0] * (n + 1)
        self.tt = [0.0] * (n + 1)
        self.ty = [0.0] * (n + 1)
        self.yy = [0.0] * (n + 1)
        for i in range(n):
            self.w[i + 1] = self.w[i] + w[i]
            self.t[i + 1] = self.t[i] + w[i] * tt[i]
            self.y[i + 1] = self.y[i] + w[i] * yy[i]
            self.tt[i + 1] = self.tt[i] + w[i] * tt[i] * tt[i]
            self.ty[i + 1] = self.ty[i] + w[i] * tt[i] * yy[i]
            self.yy[i + 1] = self.yy[i] + w[i] * yy[i] * yy[i]

    def seg_const_sse(self, a, b):
        """SSE of the best constant on bins [a, b)."""
        w = self.w[b] - self.w[a]
        if w <= 0:
            return 0.0
        sy = self.y[b] - self.y[a]
        syy = self.yy[b] - self.yy[a]
        val = syy - sy * sy / w
        return val if val > 0.0 else 0.0

    def seg_mean(self, a, b):
        w = self.w[b] - self.w[a]
        if w <= 0:
            return 0.0
        return (self.y[b] - self.y[a]) / w

    def seg_linear(self, a, b):
        """(sse, slope, intercept) of the best line on bins [a, b)."""
        w = self.w[b] - self.w[a]
        if w <= 0:
            return 0.0, 0.0, 0.0
        st = self.t[b] - self.t[a]
        sy = self.y[b] - self.y[a]
        stt = self.tt[b] - self.tt[a]
        sty = self.ty[b] - self.ty[a]
        syy = self.yy[b] - self.yy[a]
        den = w * stt - st * st
        if den <= 1e-12:
            val = syy - sy * sy / w
            return (val if val > 0 else 0.0), 0.0, sy / w
        slope = (w * sty - st * sy) / den
        inter = (sy - slope * st) / w
        sse = syy - inter * sy - slope * sty
        return (sse if sse > 0 else 0.0), slope, inter


def solve(timestamps, values):
    n = len(values)
    if n == 0:
        return "insufficient_data", None
    t = [float(x) for x in timestamps]
    v = [float(x) for x in values]

    # --- floor / inactive readings -------------------------------------
    thr = find_floor(v)
    active = [i for i in range(n) if thr is None or v[i] > thr]
    if len(active) < 4:
        active = list(range(n))
    elif thr is not None and len(active) >= 15:
        low_pos = [i for i in range(n) if v[i] <= thr]
        if (len(low_pos) >= 6 and max(low_pos) < min(active)
                and t[active[-1]] - t[active[0]] >= 14.0):
            # the "floor" block is entirely early and the kept regime is
            # long and populous: it is a genuine pre-change baseline
            active = list(range(n))
    if thr is not None and len(active) < n:
        low_pos = [i for i in range(n) if v[i] <= thr]
        pre_low = [i for i in low_pos if i < min(active)]
        post_low = [i for i in low_pos if i > max(active)]
        if (len(pre_low) >= 4 and len(post_low) >= 2
                and t[pre_low[-1]] - t[pre_low[0]] >= 5.0):
            # low readings bracket the kept block on both sides: they are
            # the series' own baseline (e.g. around a spike), not floor logs
            active = list(range(n))
    at = [t[i] for i in active]
    av = [v[i] for i in active]

    # --- rules A and B ---------------------------------------------------
    if len(active) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- glitch removal ---------------------------------------------------
    y = [math.log(x) for x in av]
    m = len(y)
    keep = [True] * m
    for i in range(m):
        neigh = [y[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < m]
        if len(neigh) < 2:
            continue
        nm = median(neigh)
        if abs(y[i] - nm) > math.log(3.0) and max(neigh) - min(neigh) < math.log(2.0):
            keep[i] = False
    ct = [at[i] for i in range(m) if keep[i]]
    cy = [y[i] for i in range(m) if keep[i]]
    cn = len(cy)
    if cn < 15:
        ct, cy, cn = at, y, m

    # --- smoothed, binned series ------------------------------------------
    s = rolling_median(cy, 2 if cn >= 5 else 0)
    nb = min(cn, 300)
    bw, bt, by = [], [], []
    for b in range(nb):
        a = b * cn // nb
        c = (b + 1) * cn // nb
        if c <= a:
            c = a + 1
        bw.append(float(c - a))
        bt.append(median(ct[a:c]))
        by.append(median(s[a:c]))
    P = Prefix(bw, bt, by)
    B = nb

    # noise scale from the raw cleaned series' residuals around its
    # rolling median (successive diffs of the smoothed series would
    # understate it several-fold)
    sigma = 1.4826 * median([abs(cy[i] - s[i]) for i in range(cn)])
    if sigma < 0.008:
        sigma = 0.008
    thresh = max(0.12, 2.0 * sigma)
    if thresh > 0.32:
        thresh = 0.32

    sse_flat = P.seg_const_sse(0, B)
    total_w = P.w[B]

    def rel_gain(sse):
        if sse_flat <= 1e-12:
            return 0.0
        return (sse_flat - sse) / sse_flat

    # observed start-to-end level gain gates any persistent change: a
    # fitted line must not manufacture a rise out of negligible drift
    eighth = max(4, B // 8)
    l_first = median(by[:max(8, B // 4)])
    l_last = max(median(by[B - eighth:]), median(by[B - 4:]))
    level_gain = l_last - l_first

    # --- step model ---------------------------------------------------------
    best_step = None  # (sse, k, delta)
    for k in range(4, B - 2):
        d = P.seg_mean(k, B) - P.seg_mean(0, k)
        if d < thresh:
            continue
        sse = P.seg_const_sse(0, k) + P.seg_const_sse(k, B)
        if best_step is None or sse < best_step[0]:
            best_step = (sse, k, d)

    # --- rise model -----------------------------------------------------------
    best_rise = None  # (sse, k, delta_end, slope)
    for k in range(6, B - 6):
        pre = P.seg_mean(0, k)
        sse_lin, slope, inter = P.seg_linear(k, B)
        if slope <= 0:
            continue
        end_level = inter + slope * bt[B - 1]
        d_end = end_level - pre
        if d_end < thresh:
            continue
        sse = P.seg_const_sse(0, k) + sse_lin
        if best_rise is None or sse < best_rise[0]:
            best_rise = (sse, k, d_end, slope)

    # --- spike model ------------------------------------------------------------
    best_spike = None  # (sse, k, e, delta)
    for k in range(4, B - 8):
        pre = P.seg_mean(0, k)
        for e in range(k + 2, B - 4):
            d = P.seg_mean(k, e) - pre
            if d < max(thresh, 0.25):
                continue
            post_d = P.seg_mean(e, B) - pre
            if post_d > 0.45 * d:
                continue
            sse = P.seg_const_sse(0, k) + P.seg_const_sse(k, e) + P.seg_const_sse(e, B)
            if best_spike is None or sse < best_spike[0]:
                best_spike = (sse, k, e, d)

    # --- decaying spike ---------------------------------------------------
    # A spike that recovers gradually (exponential decay from the peak to
    # a level still above baseline but well below the peak) is fit badly
    # by the constant-block model and loses to a plain step.  Fit
    # level + A*exp(-(t-tk)/tau) on the post-onset bins over a small tau
    # grid; with g_i = exp(-bt_i/tau) the onset dependence factors out of
    # the basis, so weighted prefix sums still give O(1) segment fits.
    # The candidate joins the spike family only when the fitted recovered
    # level is at most 0.45x the peak gain (same recovery bar as the
    # block model), and it must still beat step/rise by the usual 0.80x.
    best_decay = None  # (sse, k, e, d_peak)
    for tau in (1.5, 3.0, 6.0, 12.0):
        gg = [math.exp(-bt[i] / tau) for i in range(B)]
        pw = [0.0] * (B + 1)
        pg = [0.0] * (B + 1)
        pgg = [0.0] * (B + 1)
        pgy = [0.0] * (B + 1)
        for i in range(B):
            pw[i + 1] = pw[i] + bw[i]
            pg[i + 1] = pg[i] + bw[i] * gg[i]
            pgg[i + 1] = pgg[i] + bw[i] * gg[i] * gg[i]
            pgy[i + 1] = pgy[i] + bw[i] * gg[i] * by[i]
        for k in range(4, B - 8):
            pre = P.seg_mean(0, k)
            w = pw[B] - pw[k]
            sg = pg[B] - pg[k]
            sgg = pgg[B] - pgg[k]
            sy = P.y[B] - P.y[k]
            sgy = pgy[B] - pgy[k]
            syy = P.yy[B] - P.yy[k]
            den = w * sgg - sg * sg
            if den <= 1e-12:
                continue
            bcoef = (w * sgy - sg * sy) / den
            if bcoef <= 0:
                continue
            acoef = (sy - bcoef * sg) / w
            # fitted values live in the g basis: fit_i = acoef + bcoef*gg[i],
            # so the peak (at bin k) is acoef + bcoef*gg[k]
            d_pk = acoef + bcoef * gg[k] - pre
            if d_pk < max(thresh, 0.25):
                continue
            if acoef - pre > 0.45 * d_pk:
                continue
            e = None
            for i in range(k + 1, B - 3):
                if acoef + bcoef * gg[i] <= pre + 0.5 * d_pk:
                    e = i
                    break
            if e is None:
                continue
            sse_lin = syy - acoef * sy - bcoef * sgy
            sse = P.seg_const_sse(0, k) + (sse_lin if sse_lin > 0.0 else 0.0)
            if best_decay is None or sse < best_decay[0]:
                best_decay = (sse, k, e, d_pk)
    if best_decay is not None and (best_spike is None
                                   or best_decay[0] < best_spike[0]):
        best_spike = best_decay

    # --- choose ------------------------------------------------------------------
    # A rise or a spike must fit *dramatically* better than a plain step;
    # otherwise the simpler persistent-level explanation wins.
    if level_gain < thresh:
        # a decisive fitted delta overrides the start-to-end gate (the
        # gate mis-fires when floor removal ate the early baseline);
        # drift-scale fits (<=0.2) stay vetoed
        fitted = max([x[2] for x in (best_step,) if x is not None]
                     + [x[2] for x in (best_rise,) if x is not None]
                     + [0.0])
        if fitted < 0.35:
            best_step = None
            best_rise = None
    chosen = None
    if best_spike is not None:
        rivals = [x[0] for x in (best_step, best_rise) if x is not None]
        if not rivals or best_spike[0] <= 0.80 * min(rivals):
            chosen = ("spike", best_spike)
    if chosen is None and best_rise is not None:
        if best_step is None or best_rise[0] <= 0.80 * best_step[0]:
            chosen = ("rise", best_rise)
    if chosen is None and best_step is not None:
        chosen = ("step", best_step)
    if chosen is None and best_rise is not None:
        chosen = ("rise", best_rise)
    if chosen is None and best_spike is not None:
        chosen = ("spike", best_spike)
    if chosen is None or rel_gain(chosen[1][0]) < 0.18:
        return "no_change", None
    kind, info = chosen

    def bin_start_idx(k):
        return k * cn // nb

    def cross_onset(level, lo, hi, floor_level):
        """First index in [lo, hi) with s >= level whose following readings
        stay at/above floor_level; return (index, midpoint time)."""
        for i in range(max(1, lo), min(cn, hi)):
            if s[i] >= level and median(s[i:i + 3]) >= floor_level:
                return i, 0.5 * (ct[i - 1] + ct[i])
        return None

    def rule_c(on_idx):
        cnt = cn - on_idx
        if cnt < 2 or cnt > 5 or on_idx <= 0:
            return False
        mid = 0.5 * (ct[on_idx - 1] + ct[on_idx])
        return (ct[-1] - mid) < 7.0

    def significant(d, n1, n2):
        if n1 < 1 or n2 < 1:
            return False
        return d > 5.0 * sigma * math.sqrt(1.0 / n1 + 1.0 / n2)

    if kind == "step":
        _, k, d = info
        if not significant(d, bin_start_idx(k), cn - bin_start_idx(k)):
            return "no_change", None
        pre = P.seg_mean(0, k)
        got = cross_onset(pre + 0.5 * d, bin_start_idx(k) - 4,
                          bin_start_idx(k) + max(8, cn // 8), pre + 0.25 * d)
        if got is None:
            i = min(max(bin_start_idx(k), 1), cn - 1)
            got = (i, 0.5 * (ct[i - 1] + ct[i]))
        on_idx, onset = got
        i = on_idx
        while i > 1 and s[i - 1] >= pre + 0.20 * d:
            i -= 1
        if i != on_idx:
            on_idx = i
            onset = 0.5 * (ct[on_idx - 1] + ct[on_idx])
        if cn - on_idx <= 6 and d < 0.30:
            return "no_change", None
        if rule_c(on_idx):
            return "insufficient_data", None
        return "step_stable", onset

    if kind == "rise":
        _, k, d_end, slope = info
        if not significant(level_gain, max(8, cn // 4), cn - max(8, cn // 4)):
            return "no_change", None
        # onset is the first sustained departure from the *early* baseline;
        # search the raw cleaned series (the smoothed one lags by a reading
        # or two) but demand the following readings stay up as well
        q = max(8, cn // 4)
        ebase_s = median(s[:q])
        sig_s = 1.4826 * median([abs(x - ebase_s) for x in s[:q]])
        h = max(0.035, 1.2 * sig_s)
        if h > 0.5 * d_end:
            h = 0.5 * d_end
        lo_band = ebase_s + 0.3 * h
        on_idx = None
        for i in range(1, cn):
            if s[i] >= ebase_s + h:
                dips = sum(1 for j in range(i, cn) if s[j] < lo_band)
                if dips <= 1:
                    on_idx = i
                    break
        if on_idx is None:
            on_idx = min(max(bin_start_idx(k), 1), cn - 1)
        else:
            # walk back along the climb to where it leaves the baseline
            i = on_idx
            while (i > 1 and s[i - 1] >= ebase_s + 0.4 * h
                   and s[i - 1] - s[i] <= 0.02):
                i -= 1
            on_idx = i
        onset = 0.5 * (ct[on_idx - 1] + ct[on_idx])
        # Arbitrate with the original high-level estimator: its crossing
        # lags the true start by about H/slope days.  When that lag is
        # small (steep climb and/or noisy baseline, where a low band is
        # fooled by baseline excursions) the high-level onset is the
        # trustworthy one; for slow climbs its lag is weeks and the
        # low-band onset wins.
        ebase_r = median(cy[:q])
        sig_e = 1.4826 * median([abs(x - ebase_r) for x in cy[:q]])
        h_old = max(0.12, 2.0 * sig_e)
        _, slope_f, _ = P.seg_linear(k, B)
        if slope_f > 0 and h_old / slope_f <= 10.0:
            level = ebase_r + h_old
            hi_idx = None
            for i in range(1, cn):
                if cy[i] >= level and median(cy[i:i + 3]) >= level - 0.02:
                    dips = sum(1 for j in range(i, cn) if s[j] < level - 0.05)
                    if dips <= 1:
                        hi_idx = i
                        break
            if hi_idx is not None:
                i = hi_idx
                while (i > 1 and s[i] - s[i - 1] <= 0.06
                       and s[i - 1] - s[i] <= 0.02
                       and s[i - 1] > ebase_s + max(0.03, 0.5 * sig_e)):
                    i -= 1
                on_idx = i
                onset = 0.5 * (ct[on_idx - 1] + ct[on_idx])
        if cn - on_idx <= 6 and d_end < 0.30:
            return "no_change", None
        if rule_c(on_idx):
            return "insufficient_data", None
        # a "rise" whose post-onset level stops gaining is a step (ramp)
        seg = max(3, (cn - on_idx) // 4)
        gain_after = median(s[cn - seg:]) - median(s[on_idx:on_idx + seg])
        if gain_after < max(0.08, 0.20 * d_end):
            return "step_stable", onset
        if cn - on_idx >= 16:
            late_gain = (median(s[cn - seg:])
                         - median(s[on_idx + 2 * seg:on_idx + 3 * seg]))
            if late_gain < max(0.04, 0.06 * d_end):
                return "step_stable", onset
        return "sustained_rise", onset

    # spike
    _, k, e, d = info
    if not significant(d, bin_start_idx(k),
                        max(1, bin_start_idx(e) - bin_start_idx(k))):
        return "no_change", None
    pre = P.seg_mean(0, k)
    got = cross_onset(pre + 0.5 * d, bin_start_idx(k) - 4,
                      bin_start_idx(e) + 2, pre + 0.25 * d)
    if got is None:
        i = min(max(bin_start_idx(k), 1), cn - 1)
        got = (i, 0.5 * (ct[i - 1] + ct[i]))
    on_idx, onset = got
    post_cnt = cn - on_idx
    post_span = ct[-1] - ct[on_idx] if on_idx < cn else 0.0
    elev = sum(1 for i in range(on_idx, cn) if s[i] >= pre + 0.5 * d)
    if post_cnt >= 7 and post_span >= 10.0 and elev >= 3:
        # a restart transient sits right after a long inactive gap and
        # decays from its first reading; a genuine spike rises to a peak
        gap_before = ct[on_idx] - ct[on_idx - 1] if on_idx > 0 else 0.0
        run_end = on_idx
        cap = min(cn, bin_start_idx(e) + 2)
        while run_end < cap and cy[run_end] >= pre + 0.5 * d:
            run_end += 1
        block = [cy[i] for i in range(on_idx, run_end)]
        if gap_before >= 4.0 and len(block) >= 3:
            third = max(1, len(block) // 3)
            if median(block[:third]) - median(block[len(block) - third:]) > 0.3 * d:
                return "no_change", None
        return "spike_recovery", onset
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
