"""Classify a vibration-amplitude series into one of five labels.

Reads one JSON line per .in file (keys "timestamps", "values") and writes
one JSON line {"label", "onset_time"} per matching .out file.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data (rules A/B/C from the brief).

Method (log space, changes are multiplicative):
  * low floor readings logged during inactive periods are separated from
    active readings by the largest gap in the sorted log values, but only
    after isolated glitches are removed, so a few high glitches cannot
    masquerade as the active cluster;
  * isolated sensor glitches (far from both neighbours) are dropped;
  * the strongest level change is found by a prefix-sum scan scored with a
    two-sample t-like statistic, with a local-window fallback;
  * a second scan finds where the level returns to baseline, which
    separates spike_recovery (and brief transients) from lasting changes;
  * sustained_rise vs step_stable is decided by whether the post-change
    level keeps climbing in its later part;
  * onset is the midpoint of the readings bracketing the first persistent
    departure, refined for rises by extrapolating the early post-onset
    line back to the local pre-onset level.

Standard library only. Deterministic: no randomness, no wall clock.
"""

import json
import math
import os


def med(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def drop_glitches(y):
    """Keep mask dropping isolated readings far from BOTH neighbours.

    A reading counts as a glitch when it deviates from both adjacent
    readings by more than 0.7 in log space, on the same side. First and
    last readings are always kept. A step edge or spike edge is safe: it
    is far from only one neighbour.
    """
    n = len(y)
    keep = [True] * n
    for i in range(1, n - 1):
        d1 = y[i] - y[i - 1]
        d2 = y[i] - y[i + 1]
        if abs(d1) > 0.7 and abs(d2) > 0.7 and (d1 > 0) == (d2 > 0):
            keep[i] = False
    return keep


def noise_sigma(y):
    """Robust noise scale from first differences (MAD), floored at 0.03."""
    if len(y) < 3:
        return 0.03
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    m = med(d)
    sig = 1.4826 * med([abs(x - m) for x in d])
    return max(sig, 0.03)


def prefix_sums(y):
    ps = [0.0]
    ps2 = [0.0]
    for v in y:
        ps.append(ps[-1] + v)
        ps2.append(ps2[-1] + v * v)
    return ps, ps2


def seg_stats(ps, ps2, a, b):
    n = b - a
    s = ps[b] - ps[a]
    s2 = ps2[b] - ps2[a]
    m = s / n
    var = s2 / n - m * m
    if var < 0.0:
        var = 0.0
    return m, var


def t_score(m1, v1, n1, m2, v2, n2):
    """Two-sample t-like statistic; pooled std floored at 0.05."""
    if n1 < 2 or n2 < 2:
        return 0.0
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    sp = math.sqrt(sp2) if sp2 > 0.0 else 0.0
    if sp < 0.05:
        sp = 0.05
    return abs(m2 - m1) / (sp * math.sqrt(1.0 / n1 + 1.0 / n2))


def split_threshold(v):
    """Floor threshold from the largest gap in sorted log values, or None.

    v is the glitch-free log series in time order. A gap of at least 1.0
    in log space separates the low floor cluster from active readings.
    Guards: the low cluster must not be the majority of readings (a
    majority cluster is the baseline, not a floor), and a single prefix
    block is only split off when it is small (<=30%) or separated by a
    huge median gap (>=2.5) -- otherwise it is the pre-change level of a
    large step, which must stay active.
    """
    n = len(v)
    if n < 4:
        return None
    s = sorted(v)
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_gap < 1.0:
        return None
    thr = (s[best_i] + s[best_i + 1]) / 2.0
    low = [x for x in v if x < thr]
    if len(low) > 0.60 * n:
        return None
    idx = [i for i, x in enumerate(v) if x < thr]
    blocks = 1
    for a, b in zip(idx, idx[1:]):
        if b > a + 1:
            blocks += 1
    if blocks == 1 and idx[0] == 0:
        if len(low) <= 0.30 * n:
            return thr
        high = [x for x in v if x >= thr]
        if med(high) - med(low) >= 2.5:
            return thr
        return None
    return thr


def best_split(y):
    """Strongest upward level change: (k, jump, score) or None.

    Scans every split with prefix sums, scored by the t-like statistic.
    Accepts a clear jump (>=0.15 log, score >=5) or a large jump with a
    moderate score (>=0.35 log, score >=3.5, median jump >=0.30). The
    median jump must be at least 0.10 so a mean driven by heavy-tail
    outliers alone cannot pass.
    """
    n = len(y)
    if n < 10:
        return None
    ps, ps2 = prefix_sums(y)
    best = None
    for k in range(5, n - 4):
        m1, v1 = seg_stats(ps, ps2, 0, k)
        m2, v2 = seg_stats(ps, ps2, k, n)
        jump = m2 - m1
        if jump <= 0:
            continue
        sc = t_score(m1, v1, k, m2, v2, n - k)
        if best is None or sc > best[2]:
            best = (k, jump, sc)
    if best is None:
        return None
    k, jump, sc = best
    med_jump = med(y[k:]) - med(y[:k])
    if med_jump < 0.10:
        return None
    if jump >= 0.15 and sc >= 5.0:
        return best
    if jump >= 0.35 and sc >= 3.5 and med_jump >= 0.30:
        return best
    return None


def local_peak(y):
    """Local level change over a 12-reading window, or None.

    Fallback when the global scan finds nothing: compares the mean of the
    12 readings before j with the 12 after it. Used for changes that are
    strong locally but washed out in the whole-series means.
    """
    n = len(y)
    w = 12
    if n < 2 * w:
        return None
    ps, ps2 = prefix_sums(y)
    best = None
    for j in range(w, n - w + 1):
        m1, v1 = seg_stats(ps, ps2, j - w, j)
        m2, v2 = seg_stats(ps, ps2, j, j + w)
        jump = m2 - m1
        if jump <= 0:
            continue
        sc = t_score(m1, v1, w, m2, v2, w)
        if best is None or sc > best[2]:
            best = (j, jump, sc)
    if best is None:
        return None
    j, jump, sc = best
    if sc < 5.0 or jump < 0.15:
        return None
    if med(y[j:j + w]) - med(y[j - w:j]) < 0.10:
        return None
    return best


def peak_candidate(t, y):
    """A brief local elevation that returns to baseline, or None.

    Fallback for spikes too short for the whole-series scans: a spike
    of only a few readings barely moves the post-change mean or median,
    so best_split and local_peak miss it. Looks for a smoothed peak
    that stands clear of the series' 90th percentile and of the local
    pre-peak median, with the level returning near the pre-peak median
    afterwards. A step or rise fails the return check; a bimodal mode
    switch fails the percentile check.
    """
    n = len(y)
    if n < 15:
        return None
    s = smooth3(y)
    p75 = pct(y, 0.75)
    sig = noise_sigma(y)
    best = None
    for j in range(6, n - 6):
        pk = max(s[j:j + 6])
        if pk < p75 + 0.15:
            continue
        pre_med = med(y[max(0, j - 10):j])
        if pk - pre_med < 0.30:
            continue
        post = y[j + 6:]
        if len(post) < 5:
            continue
        post_med = med(post[-10:]) if len(post) >= 10 else med(post)
        if post_med - pre_med > 0.30:
            continue
        score = (pk - pre_med) / max(sig, 0.05)
        if best is None or score > best[2]:
            best = (j, pk - pre_med, score)
    if best is None or best[2] < 5.0:
        return None
    return best


def fit_line(t, y, a, b):
    """Least-squares line over y[a:b]; returns (slope, intercept)."""
    n = b - a
    if n < 2:
        return 0.0, (y[a] if a < len(y) else 0.0)
    mt = sum(t[a:b]) / n
    my = sum(y[a:b]) / n
    sxx = sum((t[i] - mt) ** 2 for i in range(a, b))
    sxy = sum((t[i] - mt) * (y[i] - my) for i in range(a, b))
    if sxx <= 0:
        return 0.0, my
    slope = sxy / sxx
    return slope, my - slope * mt


def walk_back(y, k, thr):
    """Walk back from index k to the last reading at/below level thr.

    Stops at the first index j where at least 2 of the 3 readings just
    before j are <= thr, i.e. the series has returned to the baseline.
    """
    j = k
    while j > 0:
        w = y[max(0, j - 3):j]
        if len(w) >= 2 and sum(1 for v in w if v <= thr) >= 2:
            return j
        j -= 1
    return 0


def onset_mid(t, j):
    """Midpoint of the readings bracketing index j (the onset estimate)."""
    if j <= 0:
        return t[0]
    if j >= len(t):
        return t[-1]
    return (t[j - 1] + t[j]) / 2.0


def smooth3(vals):
    """Median-of-3 smoothing (each value replaced by the median of itself
    and its neighbours)."""
    n = len(vals)
    return [med(vals[max(0, i - 1):min(n, i + 2)]) for i in range(n)]


def pct(v, q):
    """Quantile q of v (linear interpolation)."""
    if not v:
        return 0.0
    s = sorted(v)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def envelope_onset(t, y, k, jump):
    """First index where the level persistently departs from baseline.

    Threshold = 90th percentile of the pre-split readings plus a margin
    of max(0.05, 0.25 * jump). The median of the next 5 readings must
    exceed it, and the readings 2-12 days later must still be above it
    (when at least 3 such readings exist), so a brief transient does not
    count. Returns k when no persistent departure is found.
    """
    n = len(y)
    if k <= 0 or n < 5:
        return k
    thr = pct(y[:k], 0.90) + max(0.05, 0.25 * jump)
    for j in range(0, n - 4):
        if med(y[j:j + 5]) > thr:
            later = [y[i] for i in range(j + 1, n)
                     if 2.0 < t[i] - t[j] <= 12.0]
            if len(later) >= 3 and med(later) <= thr:
                continue
            return j
    return k


def rise_onset(t, y, j_lo, j_hi):
    """Onset of a rise by a local constant-then-line search.

    For each candidate j, fits a constant to the 12 readings before j and
    a line to the 20 readings after j, and minimises the combined squared
    error. The best j is then walked back (on the median-of-3 smoothed
    series) to the last reading at or below the pre-window median. Works
    best when the rise has a sharp early break (front-loaded rises).
    Returns (onset_time, slope, sse) or None.
    """
    n = len(y)
    w1, w2 = 12, 20
    best = None
    lo = max(w1, j_lo)
    hi = min(j_hi, n - w2)
    for j in range(lo, hi + 1):
        pre = y[j - w1:j]
        c = sum(pre) / w1
        sse_pre = sum((v - c) ** 2 for v in pre)
        slope, inter = fit_line(t, y, j, j + w2)
        if slope <= 0:
            continue
        sse_post = 0.0
        for i in range(j, j + w2):
            d = y[i] - (inter + slope * t[i])
            sse_post += d * d
        sse = sse_pre + sse_post
        if best is None or sse < best[0]:
            best = (sse, j, slope)
    if best is None:
        return None
    sse, j, slope = best
    level = med(y[j - w1:j])
    j0 = walk_back(smooth3(y), j, level)
    return (onset_mid(t, j0), slope, sse)


def early_line_onset(t, y, j0):
    """Onset of a rise by extrapolating the early post-onset line.

    Fits a line to the first 10 readings at/after the walk-back onset
    j0 and finds where it crosses the local pre-onset level (median of
    the 10 readings ending 10 before j0). Works best for uniform rises,
    where the local squared-error landscape is flat and noise-driven.
    Returns the crossing time or None.
    """
    n = len(y)
    if j0 >= n - 4:
        return None
    b = min(n, j0 + 10)
    if b - j0 < 5:
        return None
    slope, inter = fit_line(t, y, j0, b)
    if slope <= 0.003:
        return None
    if j0 > 10:
        level = med(y[j0 - 20:j0 - 10])
    else:
        level = med(y[:max(6, n // 4)])
    est = (level - inter) / slope
    if t[0] <= est <= t[j0]:
        return est
    return None


def quad_vertex(t, y, j0):
    """Vertex of a quadratic fitted to the post-onset series, or None.

    For an accelerating rise the post-onset curve is convex, and its
    vertex (where the slope is zero) marks the onset, which line-based
    methods place far too late because the early rise is nearly flat.
    Only returns a vertex when the quadratic is convex, fits the
    post-onset readings substantially better than a line (SSE ratio
    under 0.7), and the vertex lies inside the observed time range at
    or before the walk-back onset.
    """
    n = len(y)
    if n - j0 < 8:
        return None
    tt = t[j0:]
    yy = y[j0:]
    s = [0.0] * 5
    rhs = [0.0] * 3
    for a, b in zip(tt, yy):
        p = 1.0
        for i in range(5):
            s[i] += p
            p *= a
        p = 1.0
        for i in range(3):
            rhs[i] += p * b
            p *= a
    amat = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]
    bv = rhs[:]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(amat[r][col]))
        if abs(amat[piv][col]) < 1e-12:
            return None
        amat[col], amat[piv] = amat[piv], amat[col]
        bv[col], bv[piv] = bv[piv], bv[col]
        for r in range(col + 1, 3):
            f = amat[r][col] / amat[col][col]
            for cc in range(col, 3):
                amat[r][cc] -= f * amat[col][cc]
            bv[r] -= f * bv[col]
    coef = [0.0] * 3
    for r in (2, 1, 0):
        coef[r] = (bv[r] - sum(amat[r][cc] * coef[cc]
                               for cc in range(r + 1, 3))) / amat[r][r]
    a0, b0, c0 = coef
    if c0 <= 1e-6:
        return None
    vertex = -b0 / (2.0 * c0)
    if not (t[0] <= vertex <= t[j0]):
        return None
    sl, inter = fit_line(t, y, j0, n)
    sse_line = sum((y[i] - (inter + sl * t[i])) ** 2 for i in range(j0, n))
    sse_quad = sum((yy[i] - (a0 + b0 * tt[i] + c0 * tt[i] * tt[i])) ** 2
                 for i in range(len(tt)))
    if sse_line <= 0 or sse_quad >= 0.7 * sse_line:
        return None
    return vertex


def spike_test(t, y, j0, b0, sig):
    """Test whether the post-onset elevation is a spike that recovers.

    Finds where the level returns to baseline: the peak is the maximum
    of the median-of-3 smoothed post-onset series, the return threshold
    is halfway back to baseline, and k2 is the first index whose next 5
    readings have median at or below that threshold.

    Returns ('spike', k2) when the elevation is a genuine multi-reading,
    multi-day spike with recovery; ('transient', k2) when the level does
    return to baseline but the spike checks fail (a brief transient);
    None when the level never returns (a lasting change).
    """
    n = len(y)
    if j0 >= n - 5:
        return None
    s = smooth3(y)
    peak = max(s[j0:])
    peak_idx = j0 + s[j0:].index(peak)
    rise = peak - b0
    if rise < 0.15:
        return None
    thr = b0 + 0.5 * rise
    k2 = None
    for j in range(peak_idx, n - 4):
        if med(y[j:j + 5]) <= thr:
            k2 = j
            break
    if k2 is None:
        return None
    if k2 - j0 < 4 or t[k2] - t[j0] < 2.0:
        return ('transient', k2)
    peak_med = med(y[j0:k2])
    rise2 = peak_med - b0
    if rise2 < 0.15:
        return ('transient', k2)
    end_med = med(y[k2:])
    if peak_med - end_med < max(0.15, 0.30 * rise2):
        return ('transient', k2)
    if end_med - b0 > 0.5 * rise2 + 0.05:
        return ('transient', k2)
    end_sig = 1.4826 * med([abs(v - end_med) for v in y[k2:]])
    if end_med - b0 > max(0.30, 2.0 * end_sig):
        return ('transient', k2)
    return ('spike', k2)


def rule_c_tail(t, y, sig, t_full):
    """Rule C: a clear upward departure ONLY at the very end.

    The tail is the longest suffix of 2-5 readings whose median is
    elevated by at least max(0.15, 2.5*sig) over the readings before it.
    Guards: no trigger when an earlier 4-reading window already reached
    the tail level (return to an earlier high regime), when the tail is
    decaying (a transient), or when the tail is not elevated against the
    10 readings just before it (local baseline). The time condition uses
    the full active timestamps (before glitch removal): last active time
    minus the midpoint of (last pre-departure active time, first elevated
    tail time) must be under 7 days.
    """
    n = len(y)
    if n < 8:
        return False
    delta = max(0.15, 2.5 * sig)
    tail_m = None
    for m in (5, 4, 3, 2):
        if n - m < 6:
            continue
        if med(y[n - m:]) - med(y[:n - m]) >= delta:
            tail_m = m
            break
    if tail_m is None:
        return False
    tail_med = med(y[n - tail_m:])
    pre = y[:n - tail_m]
    for j in range(0, len(pre) - 3):
        if med(pre[j:j + 4]) >= tail_med - 0.10:
            return False
    if tail_m >= 4 and med(y[n - tail_m:n - tail_m + 2]) > med(y[n - 2:]) + 0.10:
        return False
    local = y[max(0, n - tail_m - 10):n - tail_m]
    if tail_med - med(local) < delta:
        return False
    first_tail_t = t[n - tail_m]
    t_pre = None
    for tt in t_full:
        if tt < first_tail_t:
            t_pre = tt
        else:
            break
    if t_pre is None:
        return False
    mid = (t_pre + first_tail_t) / 2.0
    return t_full[-1] - mid < 7.0


def classify(t, y):
    """Classify one series; returns (label, onset_time or None)."""
    ly = [math.log(v) for v in y]
    n = len(ly)
    # Glitch filter first, so a few high glitches cannot create a fake
    # floor gap; the floor threshold is found on the glitch-free series
    # but applied to the raw values (glitches during active periods
    # still count as active for rule A).
    keep_raw = drop_glitches(ly)
    clean_vals = [ly[i] for i in range(n) if keep_raw[i]]
    thr = split_threshold(clean_vals)
    if thr is None:
        active = [True] * n
    else:
        active = [v >= thr for v in ly]
    ta_full = [t[i] for i in range(n) if active[i]]
    ya_full = [ly[i] for i in range(n) if active[i]]
    # Rule A: fewer than 15 active readings.
    if len(ta_full) < 15:
        return ('insufficient_data', None)
    # Rule B: active span under 14 days.
    if ta_full[-1] - ta_full[0] < 14.0:
        return ('insufficient_data', None)
    keep = drop_glitches(ya_full)
    ta = [ta_full[i] for i in range(len(ta_full)) if keep[i]]
    ya = [ya_full[i] for i in range(len(ya_full)) if keep[i]]
    if len(ya) < 8:
        return ('no_change', None)
    sig = noise_sigma(ya)
    cand = best_split(ya)
    if cand is None:
        cand = local_peak(ya)
    if cand is None:
        cand = peak_candidate(ta, ya)
    if cand is not None:
        k, jump, sc = cand
        b0 = med(ya[:k])
        pre = ya[:k]
        sig_level = 1.4826 * med([abs(v - b0) for v in pre]) if pre else sig
        j_env = envelope_onset(ta, ya, k, jump)
        j0 = walk_back(ya, j_env, b0 + max(0.10, 2.0 * sig_level))
        # Confirmation: >=6 readings strictly before onset spanning
        # >=10 days, and >=7 at/after onset spanning >=14 days.
        pre_n = j0
        pre_span = (ta[j0 - 1] - ta[0]) if j0 > 0 else 0.0
        post_n = len(ya) - j0
        post_span = (ta[-1] - ta[j0]) if j0 < len(ya) else 0.0
        if (pre_n >= 6 and pre_span >= 10.0
                and post_n >= 7 and post_span >= 14.0):
            return _confirmed_change(ta, ya, k, jump, j0, b0, sig)
    # No confirmed change: rule C, else no change.
    if rule_c_tail(ta, ya, sig, ta_full):
        return ('insufficient_data', None)
    return ('no_change', None)


def _confirmed_change(ta, ya, k, jump, j0, b0, sig):
    """Label a confirmed change; returns (label, onset_time or None)."""
    n = len(ya)
    # Local baseline for the spike test: median of the 10 readings just
    # before onset. The whole pre-split median is unstable when the
    # baseline is bimodal (recurring operating levels); the spike departs
    # from, and recovers to, the level it had just before it.
    if j0 >= 6:
        b0_spike = med(ya[max(0, j0 - 10):j0])
    else:
        b0_spike = b0
    res = spike_test(ta, ya, j0, b0_spike, sig)
    if res is not None and res[0] == 'spike':
        return ('spike_recovery', onset_mid(ta, j0))
    if res is not None and res[0] == 'transient':
        # The level returned to baseline: a brief transient, not a
        # lasting change and not a genuine spike.
        return ('no_change', None)
    # Lasting change. Rise vs step: compare the 2nd and 4th quarters of
    # the post-onset readings (the 1st quarter may still hold the ramp
    # or transition). A rise keeps climbing; a step flattens.
    post = ya[j0:]
    m = len(post)
    q2 = med(post[m // 4:m // 2])
    q4 = med(post[3 * m // 4:])
    if q4 - q2 >= max(0.15, 0.25 * jump):
        # sustained_rise. Onset by early-line extrapolation, except for
        # front-loaded rises (early slope much steeper than the whole
        # post slope), where the local constant-then-line search wins.
        on = early_line_onset(ta, ya, j0)
        use_local = False
        b = min(n, j0 + 10)
        if b - j0 >= 5 and n - j0 >= 5:
            s_early, _ = fit_line(ta, ya, j0, b)
            s_post, _ = fit_line(ta, ya, j0, n)
            if s_post > 0.003 and s_early > 1.5 * s_post:
                use_local = True
        if use_local or on is None:
            r = rise_onset(ta, ya, max(0, j0 - 50), k)
            if r is not None:
                on = r[0]
        elif on is not None:
            # Accelerating rise: the quadratic vertex marks the onset
            # when it pulls the line-based estimate clearly earlier.
            v = quad_vertex(ta, ya, j0)
            if v is not None and v < on - 5.0:
                on = v
        if on is None:
            on = onset_mid(ta, j0)
        return ('sustained_rise', on)
    return ('step_stable', onset_mid(ta, j0))


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        stem = name[:-3]
        label, onset = 'no_change', None
        try:
            with open(os.path.join(in_dir, name), 'r',
                      encoding='utf-8') as f:
                data = json.loads(f.read())
            t = data['timestamps']
            y = data['values']
            label, onset = classify(t, y)
            if onset is not None:
                onset = max(t[0], min(t[-1], onset))
                onset = round(onset, 4)
        except Exception:
            label, onset = 'no_change', None
        out = {'label': label, 'onset_time': onset}
        with open(os.path.join(out_dir, stem + '.out'), 'w',
                  encoding='utf-8') as f:
            f.write(json.dumps(out) + '\n')


if __name__ == '__main__':
    main()
